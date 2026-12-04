import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path

st.set_page_config(page_title='CLV & Customer Segmentation',page_icon='🛍️',layout='wide')

@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent/'data'/'customer_data.csv')
df=load_data()
features=['recency_days','frequency_orders','avg_order_value','historical_revenue','monetary_per_order']
X=df[features]
y=df['actual_90d_clv']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=42)
model=RandomForestRegressor(n_estimators=160,max_depth=8,min_samples_leaf=3,random_state=42)
model.fit(X_train,y_train)
pred_test=model.predict(X_test)
# fit final model for dashboard predictions
model.fit(X,y)
df['predicted_90d_clv']=model.predict(X)
scaler=StandardScaler()
scaled=scaler.fit_transform(df[['recency_days','frequency_orders','historical_revenue']])
km=KMeans(n_clusters=4,n_init=10,random_state=42)
df['cluster']=km.fit_predict(scaled)
cluster_mean=df.groupby('cluster')[['recency_days','frequency_orders','historical_revenue','predicted_90d_clv']].mean()
# human-readable labels by relative revenue, with recency tie-break
rank=cluster_mean['historical_revenue'].rank(ascending=False).astype(int)
label_map={c: {1:'High-Value Customers',2:'Potential Customers',3:'Regular Customers',4:'Low-Value Customers'}[int(rank.loc[c])] for c in cluster_mean.index}
df['segment']=df.cluster.map(label_map)

st.title('🛍️ E-Commerce Customer Lifetime Value & Segmentation')
st.caption('December prototype • Analytics demo using a generated synthetic dataset (not real customer data)')
with st.sidebar:
    st.header('Filters')
    regions=st.multiselect('Region',sorted(df.region.unique()),default=sorted(df.region.unique()))
    segments=st.multiselect('Customer segment',sorted(df.segment.unique()),default=sorted(df.segment.unique()))
    minfreq=st.slider('Minimum order frequency',1,int(df.frequency_orders.max()),1)
filtered=df[df.region.isin(regions)&df.segment.isin(segments)&(df.frequency_orders>=minfreq)]

c1,c2,c3,c4=st.columns(4)
c1.metric('Customers',f'{len(filtered):,}')
c2.metric('Historical Revenue',f'₹{filtered.historical_revenue.sum():,.0f}')
c3.metric('Average predicted 90-day CLV',f'₹{filtered.predicted_90d_clv.mean():,.0f}' if len(filtered) else '—')
c4.metric('Model test R²',f'{r2_score(y_test,pred_test):.2f}')

left,right=st.columns(2)
with left:
    st.subheader('Customer segments')
    seg=filtered.segment.value_counts().rename_axis('Segment').reset_index(name='Customers')
    st.bar_chart(seg.set_index('Segment'))
with right:
    st.subheader('Revenue by preferred category')
    cat=filtered.groupby('preferred_category').historical_revenue.sum().sort_values(ascending=False)
    st.bar_chart(cat)

st.subheader('CLV vs purchase frequency')
if len(filtered):
    scatter=filtered[['frequency_orders','predicted_90d_clv','segment']].copy()
    st.scatter_chart(scatter,x='frequency_orders',y='predicted_90d_clv',color='segment')

st.subheader('Segment summary')
summary=filtered.groupby('segment').agg(Customers=('customer_id','count'),Avg_Recency_Days=('recency_days','mean'),Avg_Order_Frequency=('frequency_orders','mean'),Avg_Historical_Revenue=('historical_revenue','mean'),Avg_Predicted_90d_CLV=('predicted_90d_clv','mean')).round(2)
st.dataframe(summary,use_container_width=True)
st.subheader('Customer-level predictions')
show_cols=['customer_id','region','preferred_category','recency_days','frequency_orders','historical_revenue','predicted_90d_clv','segment']
st.dataframe(filtered[show_cols].sort_values('predicted_90d_clv',ascending=False),use_container_width=True)
st.download_button('Download filtered customer predictions (CSV)',filtered[show_cols].to_csv(index=False),'customer_clv_predictions.csv','text/csv')
with st.expander('Model and methodology'):
    st.write('Prototype uses Random Forest regression to estimate generated 90-day customer value. K-Means groups customers using recency, order frequency, and historical revenue. Segment names are heuristic labels based on cluster revenue rank. The model metrics are calculated on a held-out split; because the dataset is synthetic, metrics are demonstration-only.')
    st.write('Features:',', '.join(features))
    st.write('Test MAE:',round(mean_absolute_error(y_test,pred_test),2))
    st.write('Test R²:',round(r2_score(y_test,pred_test),3))
