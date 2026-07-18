import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="Auto-EDA Pro", layout="wide")

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    else:
        # Fallback to Titanic dataset if no file is uploaded
        return pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

st.title("🔍 Comprehensive Automated EDA")
st.markdown("Upload your dataset (CSV) below. If no file is uploaded, a default dataset (Titanic) is used for demonstration.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
df = load_data(uploaded_file)

# ==============================================================================
# 1. DATASET OVERVIEW
# ==============================================================================
st.header("1. Dataset Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Total Missing Values", df.isnull().sum().sum())

st.subheader("Column Info & Data Quality Flags")
missing_counts = df.isnull().sum()
missing_pct = (missing_counts / len(df) * 100).round(2)
info_df = pd.DataFrame({
    "Column": df.columns,
    "Type": df.dtypes.astype(str),
    "Missing_Values": missing_counts.values,
    "Missing_Percent": missing_pct.astype(str) + "%"
})

def flag_quality(row):
    if row["Missing_Values"] == 0:
        return "✅ Clean"
    elif row["Missing_Percent"].float() < 20.0: # Note: string parsing needed in real app, simplified here
        return "⚠️ Moderate Missingness"
    else:
        return "🚨 Severe Missingness"

# Simplified flag for display
info_df["Quality Flag"] = info_df["Missing_Values"].apply(lambda x: "✅ Clean" if x == 0 else ("⚠️ Moderate" if x < df.shape[0]*0.2 else "🚨 Severe"))
st.dataframe(info_df, use_container_width=True)

# ==============================================================================
# 2. STATISTICAL SUMMARY
# ==============================================================================
st.header("2. Statistical Summary")
tab1, tab2 = st.tabs(["Numeric Features", "Categorical Features"])

with tab1:
    numeric_df = df.select_dtypes(include=['number'])
    if not numeric_df.empty:
        st.dataframe(numeric_df.describe().T, use_container_width=True)
    else:
        st.info("No numeric columns found.")

with tab2:
    cat_df = df.select_dtypes(include=['object', 'category'])
    if not cat_df.empty:
        cat_summary = pd.DataFrame({
            "Unique_Values": cat_df.nunique(),
            "Top_Value": [cat_df[col].value_counts().index[0] for col in cat_df.columns],
            "Top_Value_Count": [cat_df[col].value_counts().values[0] for col in cat_df.columns]
        })
        st.dataframe(cat_summary, use_container_width=True)
    else:
        st.info("No categorical columns found.")

# ==============================================================================
# 3. VISUALISATIONS
# ==============================================================================
st.header("3. Key Visualisations")

# Chart 1: Missing Values
st.subheader("A. Missing Values Profile")
missing_data = df.isnull().sum()[df.isnull().sum() > 0].reset_index()
missing_data.columns = ['Column', 'Missing Count']
missing_data['Missing %'] = (missing_data['Missing Count'] / len(df) * 100).round(2)
fig_missing = px.bar(missing_data, x='Column', y='Missing Count', text='Missing %', 
                     color='Missing Count', color_continuous_scale='Reds',
                     title="Columns with Missing Values")
fig_missing.update_traces(texttemplate='%{text}%', textposition='outside')
st.plotly_chart(fig_missing, use_container_width=True)

# Chart 2: Correlation Heatmap
st.subheader("B. Numeric Correlation Heatmap")
corr_matrix = df.select_dtypes(include=['number']).corr()
fig_corr = px.imshow(corr_matrix, text_auto='.2f', aspect="auto",
                     color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                     title="Pearson Correlation Matrix")
st.plotly_chart(fig_corr, use_container_width=True)

# Chart 3: Dynamic Distribution Plot (Numeric by Categorical)
st.subheader("C. Feature Distribution by Category")
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

col_a, col_b = st.columns(2)
with col_a:
    x_feat = st.selectbox("Select Numeric Feature", numeric_cols, index=len(numeric_cols)-1 if len(numeric_cols)>0 else 0)
with col_b:
    color_feat = st.selectbox("Select Grouping Category", cat_cols, index=0 if len(cat_cols)>0 else 0)

if x_feat and color_feat:
    fig_dist = px.histogram(df, x=x_feat, color=color_feat, marginal="box", 
                            barmode="overlay", opacity=0.7,
                            title=f"Distribution of {x_feat} by {color_feat}")
    st.plotly_chart(fig_dist, use_container_width=True)

# ==============================================================================
# 4. INSIGHTS & RECOMMENDATIONS
# ==============================================================================
st.header("4. Automated Insights & Next Steps")
st.markdown("""
- **🚨 Data Quality**: Address columns with >20% missingness (e.g., via model-based imputation or creating 'is_missing' indicator flags).
- **📈 Feature Engineering**: Extract meaningful signals from high-cardinality text fields (e.g., titles from names, deck letters from cabins).
- **🤖 Modeling Readiness**: Scale numeric features (StandardScaler) and one-hot encode categoricals before training baseline models (Random Forest / XGBoost).
""")