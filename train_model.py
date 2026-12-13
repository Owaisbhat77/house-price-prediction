"""House price prediction with feature engineering + model comparison.
Dataset is generated with a sensible logic: location and size push price up, age pulls it down,
so the models have a real pattern to learn. Run: python train_model.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, os, json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
np.random.seed(42); os.makedirs("data",exist_ok=True); os.makedirs("output",exist_ok=True)
n=2000
city=np.random.choice(["Delhi","Mumbai","Bengaluru","Pune","Srinagar","Jaipur"],n,p=[.2,.25,.2,.15,.08,.12])
city_factor={"Delhi":1.5,"Mumbai":1.9,"Bengaluru":1.4,"Pune":1.1,"Srinagar":0.7,"Jaipur":0.9}
area=np.random.normal(1200,450,n).clip(350,4000).round(0)
bhk=np.clip(np.round(area/450+np.random.normal(0,.6,n)),1,6).astype(int)
age=np.random.randint(0,30,n); dist=np.random.uniform(0.5,25,n).round(1)
price=(area*5200*np.array([city_factor[c] for c in city]) + bhk*180000 - age*22000 - dist*45000 + np.random.normal(0,450000,n))/100000
df=pd.DataFrame({"city":city,"area_sqft":area,"bhk":bhk,"bathrooms":np.clip(bhk+np.random.choice([-1,0,0,1],n),1,5),
                 "age_years":age,"distance_to_centre_km":dist,"price_lakh":price.round(2)})
df.to_csv("data/houses.csv",index=False); print("Dataset:",df.shape)
# feature engineering
df["price_per_sqft"]=df["price_lakh"]*100000/df["area_sqft"]
df["rooms_total"]=df["bhk"]+df["bathrooms"]
df["is_new"]= (df["age_years"]<=2).astype(int)
X=pd.get_dummies(df.drop(columns=["price_lakh","price_per_sqft"]), columns=["city"], drop_first=True)
y=df["price_lakh"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
scaler=StandardScaler(); Xtr=scaler.fit_transform(X_train); Xte=scaler.transform(X_test)
results={}
for name,model in [("Ridge",Ridge(alpha=10)),("Random Forest",RandomForestRegressor(n_estimators=250,random_state=42,n_jobs=-1)),
                   ("Gradient Boosting",GradientBoostingRegressor(random_state=42))]:
    model.fit(Xtr if name=="Ridge" else X_train, y_train)
    pred=model.predict(Xte if name=="Ridge" else X_test)
    results[name]={"MAE_lakh":round(float(mean_absolute_error(y_test,pred)),2),
                   "RMSE_lakh":round(float(np.sqrt(mean_squared_error(y_test,pred))),2),
                   "R2":round(float(r2_score(y_test,pred)),4)}
    if name=="Random Forest":
        imp=pd.Series(model.feature_importances_,index=X.columns).sort_values(ascending=False)
        plt.figure(figsize=(8,4)); sns.barplot(x=imp.values,y=imp.index); plt.title("Feature Importance - Random Forest")
        plt.tight_layout(); plt.savefig("output/feature_importance.png",dpi=150); plt.close()
        print("Top features:\n",imp.head().round(3))
print(json.dumps(results,indent=2)); json.dump(results,open("output/metrics.json","w"),indent=2)
pd.DataFrame(results).T.to_csv("output/model_comparison.csv")
print("Saved output/metrics.json, output/model_comparison.csv, output/feature_importance.png")
