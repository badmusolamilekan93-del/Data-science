import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import classification_report, confusion_matrix

# ── 1. PAGE CONFIG
st.set_page_config(
    page_title="Credit Card Approval Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── 2. DATA & MODEL LOADING
@st.cache_resource
def load_artifacts():
    try:
        model_pipeline  = joblib.load("gradient_boosting_pipeline.pkl")
        feature_columns = joblib.load("approval_feature_columns.pkl")
        return model_pipeline, feature_columns
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        st.stop()

@st.cache_data
def load_data():
    return pd.read_csv("clean_credit_card_approval.csv")


# ── 3. HELPER LOGIC
def predict_approval(customer_data, model_pipeline, feature_columns):
    customer_df = pd.DataFrame([customer_data]).reindex(columns=feature_columns)

    prediction_label = model_pipeline.predict(customer_df)[0]
    probability      = model_pipeline.predict_proba(customer_df)[0]
    classes          = list(model_pipeline.classes_)
    approved_prob    = probability[classes.index('Approved')]

    # real-world sanity rules
    if customer_data['total_income'] < 100000 or customer_data['applicant_age'] < 21:
        prediction_label = 'Rejected'
        approved_prob    = min(approved_prob, 0.25)

    if approved_prob >= 0.60:
        risk = ("Low",    "🟢")
    elif approved_prob >= 0.30:
        risk = ("Medium", "🟡")
    else:
        risk = ("High",   "🔴")

    return {
        'prediction'          : prediction_label,
        'approved_probability': approved_prob,
        'rejected_probability': 1 - approved_prob,
        'risk_level'          : risk[0],
        'risk_color'          : risk[1]
    }

# plotly layout defaults
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font_color='#e8eaf6',
    margin=dict(t=30, b=20),
    xaxis=dict(gridcolor='#1e2640'),
    yaxis=dict(gridcolor='#1e2640')
)

# ── 4. PAGE SECTIONS

# ── Overview
def show_overview(feature_columns):
    st.title("💳 Credit Card Approval Dashboard")
    st.markdown("### Project Overview")
    st.info("""
    This system predicts credit card application outcomes using a Gradient Boosting Classifier.
    It accounts for class imbalance and implements risk-based categorization.
    """)

    # ── KPI Cards
    df = load_data()
    total_applicants = len(df)
    total_approved   = (df['status'] == 'Approved').sum()
    total_rejected   = (df['status'] == 'Rejected').sum()
    approval_rate    = total_approved / total_applicants * 100
    
    st.markdown("#### 📌 Dataset Overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Applicants", f"{total_applicants:,}")
    k2.metric("Total Approved",   f"{total_approved:,}",  f"{approval_rate:.1f}% approval rate")
    k3.metric("Total Rejected",   f"{total_rejected:,}",  f"{100 - approval_rate:.1f}% rejection rate")
    k4.metric("Total Features",   f"{len(feature_columns)}")

    

    st.markdown("---")
    with st.expander("View Model Features"):
        st.write(feature_columns)

def show_eda():
    st.title("📊 Exploratory Data Analysis")
    df = load_data()

    # ── KPI Cards
    approved_df = df[df['status'] == 'Approved']
    rejected_df = df[df['status'] == 'Rejected']

    st.markdown("#### 📌 Key Dataset Metrics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Records",        f"{len(df):,}")
    k2.metric("Approval Rate",         f"{len(approved_df)/len(df)*100:.1f}%")
    k3.metric("Avg Income (Approved)", f"₦{approved_df['total_income'].mean():,.0f}")
    k4.metric("Avg Income (Rejected)", f"₦{rejected_df['total_income'].mean():,.0f}")

  
    st.markdown("---")

    # ── Row 1: Approval status pie & Income histogram
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Approval Status Distribution")
        status_counts = df['status'].value_counts().reset_index()
        status_counts.columns = ['status', 'count']
        fig = px.pie(
            status_counts,
            names='status',
            values='count',
            color='status',
            color_discrete_map={'Approved': '#22c55e', 'Rejected': '#ef4444'},
            hole=0.45
        )
        fig.update_traces(textposition='outside', textinfo='percent+label')
        fig.update_layout(**{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ['xaxis', 'yaxis']})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Income Distribution")
        fig = px.histogram(
            df, x='total_income', nbins=40,
            color_discrete_sequence=['#818cf8'],
            labels={'total_income': 'Total Income (₦)'}
        )
        fig.update_layout(**PLOTLY_LAYOUT, bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 2: Age histogram & Income by status boxplot
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Age Distribution")
        fig = px.histogram(
            df, x='applicant_age', nbins=30,
            color_discrete_sequence=['#38bdf8'],
            labels={'applicant_age': 'Applicant Age'}
        )
        fig.update_layout(**PLOTLY_LAYOUT, bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Income by Approval Status")
        fig = px.box(
            df, x='status', y='total_income',
            color='status',
            color_discrete_map={'Approved': '#22c55e', 'Rejected': '#ef4444'},
            labels={'total_income': 'Total Income (₦)', 'status': 'Status'}
        )
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 3: Income type & Housing type horizontal bars
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Income Type Breakdown")
        income_counts = df['income_type'].value_counts().reset_index()
        income_counts.columns = ['income_type', 'count']
        fig = px.bar(
            income_counts, x='count', y='income_type', orientation='h',
            color='count', color_continuous_scale='Purples',
            labels={'income_type': 'Income Type', 'count': 'Count'}
        )
        fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        st.subheader("Housing Type Breakdown")
        housing_counts = df['housing_type'].value_counts().reset_index()
        housing_counts.columns = ['housing_type', 'count']
        fig = px.bar(
            housing_counts, x='count', y='housing_type', orientation='h',
            color='count', color_continuous_scale='Blues',
            labels={'housing_type': 'Housing Type', 'count': 'Count'}
        )
        fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 4: Age vs Income scatter
    st.subheader("Age vs Income by Approval Status")
    fig = px.scatter(
        df.sample(min(1000, len(df))),
        x='applicant_age', y='total_income',
        color='status',
        color_discrete_map={'Approved': '#22c55e', 'Rejected': '#ef4444'},
        opacity=0.6,
        labels={'applicant_age': 'Age', 'total_income': 'Total Income (₦)'}
    )
    fig.update_layout(**PLOTLY_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    # ── Row 5: Good debt vs Bad debt by status
    st.subheader("Good Debt vs Bad Debt by Status")
    fig = px.scatter(
        df.sample(min(1000, len(df))),
        x='total_good_debt', y='total_bad_debt',
        color='status',
        color_discrete_map={'Approved': '#22c55e', 'Rejected': '#ef4444'},
        opacity=0.6,
        labels={'total_good_debt': 'Good Debt', 'total_bad_debt': 'Bad Debt'}
    )
    fig.update_layout(**PLOTLY_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


# ── Model Performance
def show_performance(model_pipeline):
    st.title("📈 Model Performance")
    df = load_data()

    features_to_drop = [
        'applicant_id', 'owned_mobile_phone', 'applicant_gender',
        'owned_phone', 'owned_email', 'owned_work_phone', 'education_type'
    ]
    drop_cols = [c for c in features_to_drop if c in df.columns]
    df_model  = df.drop(columns=drop_cols)
    X = df_model.drop('status', axis=1)
    y = df_model['status']

    y_pred  = model_pipeline.predict(X)
    y_proba = model_pipeline.predict_proba(X)
    classes = list(model_pipeline.classes_)
    approved_idx = classes.index('Approved')

    from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
    acc       = accuracy_score(y, y_pred)
    auc       = roc_auc_score(y, y_proba[:, approved_idx])
    precision = precision_score(y, y_pred, pos_label='Approved', zero_division=0)
    recall    = recall_score(y, y_pred, pos_label='Approved', zero_division=0)
    f1        = f1_score(y, y_pred, pos_label='Approved', zero_division=0)
    total_approved = (y == 'Approved').sum()
    total_rejected = (y == 'Rejected').sum()

    # ── KPI Cards
    st.markdown("#### 📌 Model Performance Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy",       f"{acc:.2%}")
    k2.metric("ROC AUC Score",  f"{auc:.4f}")
    k3.metric("Precision",      f"{precision:.2%}")
    k4.metric("Recall",         f"{recall:.2%}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Classification Report")
        report    = classification_report(y, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df, use_container_width=True)

    with col2:
        st.subheader("Confusion Matrix")
        cm     = confusion_matrix(y, y_pred)
        labels = model_pipeline.classes_
        fig = px.imshow(
            cm, text_auto=True,
            x=labels, y=labels,
            color_continuous_scale='Blues',
            labels=dict(x="Predicted", y="Actual", color="Count")
        )
        fig.update_layout(**{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ['xaxis', 'yaxis']})
        st.plotly_chart(fig, use_container_width=True)

    # ── Probability distribution
    st.subheader("Prediction Probability Distribution")
    probabilities = model_pipeline.predict_proba(X)
    classes       = list(model_pipeline.classes_)
    approved_idx  = classes.index('Approved')
    prob_df = pd.DataFrame({
        'Approved Probability': probabilities[:, approved_idx],
        'Actual Status'       : y
    })
    fig = px.histogram(
        prob_df, x='Approved Probability', color='Actual Status',
        nbins=50, barmode='overlay', opacity=0.7,
        color_discrete_map={'Approved': '#22c55e', 'Rejected': '#ef4444'}
    )
    fig.update_layout(**PLOTLY_LAYOUT, bargap=0.02)
    st.plotly_chart(fig, use_container_width=True)


# ── Feature importance helper
def get_feature_importance(model_pipeline, feature_columns):
    try:
        classifier = model_pipeline.named_steps['classifier']
        preprocessor = model_pipeline.named_steps['preprocessor']

        num_features = list(preprocessor.transformers_[0][2])
        cat_features = list(preprocessor.transformers_[1][2])
        onehot       = preprocessor.named_transformers_['cat'].named_steps['onehot']
        cat_names    = list(onehot.get_feature_names_out(cat_features))
        all_names    = num_features + cat_names

        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
        elif hasattr(classifier, 'coef_'):
            importances = np.abs(classifier.coef_[0])
        else:
            return None

        fi_df = pd.DataFrame({
            'Feature'   : all_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False).head(15)
        return fi_df
    except Exception:
        return None


# ── Prediction Interface
def show_prediction_interface(model_pipeline, feature_columns):
    st.header("💳 Credit Card Approval Prediction")
    st.write("Predict whether a credit card application will be approved based on the applicant's profile.")

    st.markdown("----")
    st.subheader("Enter Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Personal Information**")
        age = st.number_input(
            "Age *",
            min_value=18, max_value=75, value=35,
            help="Applicant's age in years"
        )
        children = st.number_input(
            "Total Children *",
            min_value=0, max_value=10, value=0,
            help="Number of children"
        )
        family_members = st.number_input(
            "Total Family Members *",
            min_value=1, max_value=10, value=2,
            help="Total number of family members"
        )
        family_status = st.selectbox(
            "Family Status",
            options=["Married", "Single / Not Married", "Civil Marriage", "Separated", "Widow"],
            help="Applicant's marital/family status"
        )
        car = st.selectbox(
            "Owns a Car?",
            options=["Yes", "No"],
            help="Whether the applicant owns a car"
        )
        realty = st.selectbox(
            "Owns Property?",
            options=["Yes", "No"],
            help="Whether the applicant owns real estate"
        )

    with col2:
        st.markdown("**Financial & Employment Information**")
        income = st.number_input(
            "Annual Income (₦) *",
            min_value=0, value=150000, step=5000,
            help="Applicant's total annual income"
        )
        loan_amount = st.number_input(
            "Requested Loan Amount (₦)",
            min_value=0, value=50000, step=10000,
            help="Credit limit or loan amount being requested"
        )
        income_type = st.selectbox(
            "Employment Status *",
            options=["Working", "Commercial Associate", "Pensioner", "State Servant", "Student"],
            help="Primary source of income / employment type"
        )
        working_years = st.number_input(
            "Years of Working *",
            min_value=0, max_value=50, value=5,
            help="Total years of continuous employment"
        )
        good_debt = st.number_input(
            "Credit History — Good Debt *",
            min_value=0, value=18, step=1,
            help="Number of on-time payments / positive credit entries"
        )
        bad_debt = st.number_input(
            "Credit History — Bad Debt *",
            min_value=0, value=0, step=1,
            help="Number of missed/late payments or defaults"
        )
        housing = st.selectbox(
            "Housing Type",
            options=["House / Apartment", "Rented Apartment", "With Parents",
                     "Municipal Apartment", "Office Apartment", "Co-op Apartment"],
            help="Type of housing the applicant lives in"
        )
        job = st.selectbox(
            "Job Title",
            options=["Laborers", "Core Staff", "Managers", "Drivers",
                     "High Skill Tech Staff", "Medicine Staff", "Security Staff",
                     "Cooking Staff", "Cleaning Staff", "Private Service Staff",
                     "Low-Skill Laborers", "Waiters/Barmen Staff", "Secretaries",
                     "Sales Staff", "Accountants", "IT Staff", "HR Staff", "Realty Agents"],
            help="Applicant's current job title"
        )

    st.markdown("----")

    if st.button("🔍 Predict Approval Status", type='primary', use_container_width=True):

        if income <= 0:
            st.error("⚠️ Please enter a valid income amount.")
            return

        customer_data = {
            'owned_car'           : car,
            'owned_realty'        : realty,
            'total_children'      : children,
            'total_income'        : income,
            'income_type'         : income_type,
            'family_status'       : family_status,
            'housing_type'        : housing,
            'job_title'           : job,
            'total_family_members': family_members,
            'applicant_age'       : age,
            'years_of_working'    : working_years,
            'total_bad_debt'      : bad_debt,
            'total_good_debt'     : good_debt
        }

        st.subheader("📈 Prediction Analysis")

        with st.spinner("Analyzing applicant data..."):
            result = predict_approval(customer_data, model_pipeline, feature_columns)

            # ── Prediction result
            if result['prediction'] == 'Approved':
                st.success("### ✅ Prediction: Credit Card Application APPROVED")
            else:
                st.error("### ⚠️ Prediction: Credit Card Application REJECTED")

            # ── Risk level
            st.write(f"***Risk Color: {result['risk_color']}  |  Risk Level: {result['risk_level']}***")

            # ── Probability metrics
            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Approval Probability",
                    value=f"{result['approved_probability']:.1%}"
                )
            with col2:
                st.metric(
                    "Rejection Probability",
                    value=f"{result['rejected_probability']:.1%}"
                )

            # ── Gauge + Bar charts
            gc1, gc2 = st.columns(2)
            with gc1:
                bar_color = (
                    '#22c55e' if result['approved_probability'] >= 0.6
                    else '#facc15' if result['approved_probability'] >= 0.3
                    else '#ef4444'
                )
                fig = go.Figure(go.Indicator(
                    mode  = "gauge+number",
                    value = result['approved_probability'] * 100,
                    number= {'suffix': '%', 'font': {'size': 36}},
                    gauge = {
                        'axis'     : {'range': [0, 100], 'tickcolor': '#9ca3c8'},
                        'bar'      : {'color': bar_color},
                        'steps'    : [
                            {'range': [0,  30],  'color': 'rgba(239,68,68,0.15)'},
                            {'range': [30, 60],  'color': 'rgba(250,204,21,0.15)'},
                            {'range': [60, 100], 'color': 'rgba(34,197,94,0.15)'}
                        ],
                        'threshold': {'line': {'color': 'white', 'width': 3},
                                      'thickness': 0.75, 'value': 60}
                    },
                    title={'text': "Approval Score", 'font': {'size': 14}}
                ))
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                                  height=260, margin=dict(t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)

            with gc2:
                fig = go.Figure(go.Bar(
                    x=['Approved', 'Rejected'],
                    y=[result['approved_probability'] * 100, result['rejected_probability'] * 100],
                    marker_color=['#22c55e', '#ef4444'],
                    text=[f"{result['approved_probability']:.1%}", f"{result['rejected_probability']:.1%}"],
                    textposition='outside'
                ))
                fig.update_layout(
                    **{k: v for k, v in PLOTLY_LAYOUT.items() if k != 'yaxis'},
                    yaxis=dict(range=[0, 115], gridcolor='#1e2640', title='Probability (%)'),
                    height=260
                )
                st.plotly_chart(fig, use_container_width=True)

            # ── Interpretation
            st.markdown("---")
            st.subheader("💡 Interpretation")
            if result['risk_level'] == "High":
                st.warning("""
                    **High Risk Applicant**
                    - Significant risk factors detected
                    - High probability of rejection
                    - Secured credit card may be more appropriate
                    - Additional documentation required
                    - Monitor closely before any approval
                """)
            elif result['risk_level'] == "Medium":
                st.info("""
                    **Medium Risk Applicant**
                    - Moderate credit profile detected
                    - Some risk factors present
                    - Consider a lower credit limit initially
                    - Monitor account activity regularly
                """)
            else:
                st.success("""
                    **Low Risk Applicant**
                    - Strong credit profile detected
                    - High likelihood of responsible repayment
                    - Eligible for standard credit card products
                    - Consider offering premium card options
                """)

            # ── Applicant summary
            st.markdown("---")
            st.subheader("👤 Applicant Summary")
            summary_col1, summary_col2 = st.columns(2)
            with summary_col1:
                st.write(f"***Age***: {age} years")
                st.write(f"***Family Status***: {family_status}")
                st.write(f"***Total Children***: {children}")
                st.write(f"***Family Members***: {family_members}")
                st.write(f"***Owns Car***: {car}")
                st.write(f"***Owns Property***: {realty}")
            with summary_col2:
                st.write(f"***Annual Income***: ₦{income:,.0f}")
                st.write(f"***Loan Amount Requested***: ₦{loan_amount:,.0f}")
                st.write(f"***Employment Status***: {income_type}")
                st.write(f"***Years Working***: {working_years}")
                st.write(f"***Housing Type***: {housing}")
                st.write(f"***Job Title***: {job}")
            st.write(f"***Good Debt***: {good_debt}  |  ***Bad Debt***: {bad_debt}")

            # ── Feature Importance
            st.markdown("---")
            st.subheader("📊 Feature Importance — Key Approval Drivers")
            st.caption("Top 15 features the model relies on most when making approval decisions.")

            fi_df = get_feature_importance(model_pipeline, feature_columns)
            if fi_df is not None:
                fig = px.bar(
                    fi_df.sort_values('Importance'),
                    x='Importance', y='Feature',
                    orientation='h',
                    color='Importance',
                    color_continuous_scale='Teal',
                    labels={'Importance': 'Importance Score', 'Feature': 'Feature'}
                )
                fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=450)
                st.plotly_chart(fig, use_container_width=True)
                top3 = fi_df.head(3)['Feature'].tolist()
                st.info(f"🔑 **Top 3 Key Approval Drivers:** `{top3[0]}` → `{top3[1]}` → `{top3[2]}`")
            else:
                st.warning("Feature importance could not be extracted from this model.")

            # ── High-Risk Profile
            st.markdown("---")
            st.subheader("⚠️ High-Risk Applicant Profile")
            risk_flags = []
            if bad_debt >= 3:
                risk_flags.append(f"🔴 **High bad debt count ({bad_debt})** — indicates missed/late payments")
            if income < 100000:
                risk_flags.append(f"🔴 **Low income (₦{income:,.0f})** — below minimum threshold of ₦100,000")
            if age < 25:
                risk_flags.append(f"🟡 **Young applicant ({age} yrs)** — limited credit history likely")
            if working_years < 2:
                risk_flags.append(f"🟡 **Short employment history ({working_years} yrs)** — income stability concern")
            if income > 0 and loan_amount > income * 0.5:
                risk_flags.append(f"🔴 **High loan-to-income ratio ({loan_amount/income*100:.0f}%)** — repayment risk")
            if good_debt < 5:
                risk_flags.append(f"🟡 **Low good debt count ({good_debt})** — thin credit history")
            if income_type == "Student":
                risk_flags.append("🟡 **Student income type** — unstable income source")
            if housing == "Rented Apartment":
                risk_flags.append("🟡 **Rented accommodation** — no asset collateral")
            if risk_flags:
                for flag in risk_flags:
                    st.markdown(f"- {flag}")
            else:
                st.success("✅ No major risk flags detected for this applicant.")

            # ── Fairness & Bias
            st.markdown("---")
            st.subheader("⚖️ Fairness & Bias in Lending")
            st.write("📌 Understanding Model Fairness — Click to expand" )
            st.write("""
                #### Why Fairness Matters in Credit Decisions
                Machine learning models trained on historical lending data can **inherit and amplify existing biases**.
                This can lead to unfair outcomes for certain groups of applicants.

                ---

                #### 🔍 Potential Sources of Bias in this Model
                | Source | Risk |
                |--------|------|
                | **Income Type** | Pensioners or students may be systematically disadvantaged |
                | **Housing Type** | Renters may score lower than homeowners regardless of creditworthiness |
                | **Job Title** | Low-skill jobs may correlate with rejection, not repayment ability |
                | **Family Status** | Single applicants may be treated differently than married ones |
                | **Age** | Young applicants may face higher rejection due to thin credit history |

                ---

                #### ✅ Fairness Best Practices Applied
                - **`class_weight='balanced'`** handles the severe class imbalance (99.6% Approved vs 0.4% Rejected)
                - **`handle_unknown='ignore'`** in OneHotEncoder treats unseen categories neutrally
                - **Sanity rules** (minimum income ₦100,000, minimum age 21) enforce regulatory-like constraints

                ---

                #### ⚠️ Known Limitations
                - Dataset has **very few rejected applicants (0.4%)** — rejection predictions carry high uncertainty
                - **Job title and housing type** may act as proxies for socioeconomic status
                - This model is a **decision support tool**, not an automated decision-maker
                - Human review is strongly recommended for all borderline cases

                ---

                #### 📋 Recommended Actions for Fairness
                1. **Audit outcomes** regularly by demographic group (age, gender, region)
                2. **Monitor rejection rates** across income types and job categories
                3. **Implement appeal mechanisms** for rejected applicants
                4. **Retrain periodically** with updated, more balanced data
                5. **Comply with lending regulations** — provide clear reasons for rejection
                """)

            # ── Recommendation
            st.markdown("---")
            st.subheader("📋 Recommendation")
            if result['approved_probability'] >= 0.60:
                st.markdown("""
                    1. **Approve Application**: Proceed with standard credit card issuance
                    2. **Credit Limit**: Offer competitive limit based on income
                    3. **Premium Products**: Consider rewards or cashback cards
                    4. **Upsell Opportunity**: Introduce additional banking products
                    5. **Retention**: Enroll in loyalty or rewards program
                """)
            elif result['approved_probability'] >= 0.30:
                st.markdown("""
                    1. **Conditional Approval**: Consider approving with a lower credit limit
                    2. **Additional Documents**: Request proof of income or employment
                    3. **Secured Option**: Offer a secured credit card as an alternative
                    4. **Review Period**: Schedule a 6-month account review
                    5. **Financial Advice**: Guide applicant on improving credit score
                """)
            else:
                st.markdown("""
                    1. **Decline Application**: Does not meet current requirements
                    2. **Feedback**: Inform applicant of specific reasons for rejection
                    3. **Improvement Plan**: Advise steps to strengthen future applications
                    4. **Alternative Products**: Suggest savings account or prepaid card
                    5. **Re-application**: Encourage reapplying after 6–12 months of improvement
                """)

    # footer
    st.markdown("---")
    st.caption("Credit Card Approval Prediction System | Powered by Gradient Boosting Model")


# ── 5. MAIN EXECUTION
def main():
    model_pipeline, feature_columns = load_artifacts()

    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio("Go to", [
        "Overview",
        "EDA Visualization",
        "Model Performance",
        "Prediction Interface"
    ])

    if page == "Overview":
        show_overview(feature_columns)
    elif page == "EDA Visualization":
        show_eda()
    elif page == "Model Performance":
        show_performance(model_pipeline)
    elif page == "Prediction Interface":
        show_prediction_interface(model_pipeline, feature_columns)

    st.sidebar.divider()
    st.sidebar.caption("System v1.0 | Powered by Gradient Boosting")


if __name__ == "__main__":
    main()