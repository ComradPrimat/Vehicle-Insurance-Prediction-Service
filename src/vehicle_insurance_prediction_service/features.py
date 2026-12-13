import pandas as pd

FEATURES = ['Gender','Age','Driving_License','Region_Code','Previously_Insured','Vehicle_Age','Vehicle_Damage','Annual_Premium','Policy_Sales_Channel','Vintage']
CATEGORICAL = ['Gender','Driving_License','Region_Code','Previously_Insured','Vehicle_Age','Vehicle_Damage','Policy_Sales_Channel']
def prepare(frame):
    x = frame[FEATURES].copy()
    for col in CATEGORICAL:
        if col in ['Region_Code','Policy_Sales_Channel']:
            x[col] = pd.to_numeric(x[col], errors='raise').astype('int64')
        x[col] = x[col].fillna('Unknown').astype(str)
    return x
