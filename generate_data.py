import pandas as pd, numpy as np
from pathlib import Path
rng=np.random.default_rng(42)
N=1500
cutoff=pd.Timestamp('2026-11-30')
rows=[]
for i in range(N):
    customer=f'CUST{i+1:05d}'
    latent=rng.choice(['high','medium','low'],p=[.18,.47,.35])
    freq={'high':rng.integers(8,24),'medium':rng.integers(3,10),'low':rng.integers(1,4)}[latent]
    avg={'high':rng.uniform(900,4000),'medium':rng.uniform(400,1800),'low':rng.uniform(200,900)}[latent]
    dates= cutoff-pd.to_timedelta(rng.integers(5,730),unit='D')
    recency=int((cutoff-dates).days)
    total=rng.uniform(.75,1.35)*freq*avg
    future=({'high':rng.uniform(3000,16000),'medium':rng.uniform(1000,6500),'low':rng.uniform(0,2500)}[latent])
    rows.append([customer,recency,freq,round(avg,2),round(total,2),round(total/freq,2),rng.choice(['Electronics','Fashion','Home','Beauty','Sports']),rng.choice(['North','South','East','West','Central']),round(future,2)])
df=pd.DataFrame(rows,columns=['customer_id','recency_days','frequency_orders','avg_order_value','historical_revenue','monetary_per_order','preferred_category','region','actual_90d_clv'])
df.to_csv(Path(__file__).parent/'data'/'customer_data.csv',index=False)
print('Saved synthetic customer data:',len(df))
