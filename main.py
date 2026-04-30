#!/usr/bin/env python
# coding: utf-8

# In[1]:


# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session


# ## Import & Load Data

# In[2]:


df = pd.read_csv("data/creditcard_fake.csv")
df


# ## Basic Info

# In[3]:


df.head(15)


# In[4]:


df.tail(15)


# In[5]:


df.info()


# In[6]:


df.describe()


# ## Checking for Missing Values

# In[7]:


df.isnull().sum()


# ## Checking for Duplicate Rows

# In[8]:


df.duplicated().sum()


# In[9]:


dup = df[df.duplicated(keep=False)]
dup['Class'].value_counts()


# In[10]:


df['Class'].value_counts(normalize=True)


# ## boxplot : Amount vs Fraud

# In[11]:


sns.boxplot(x='Class', y='Amount', data=df)


# ## Correlation with Class

# In[12]:


corr = df.corr()['Class'].sort_values()
corr


# In[13]:


corr_df = corr.drop('Class').reset_index()
corr_df.columns = ['Feature', 'Correlation']

fig = px.bar(
    corr_df,
    x='Correlation',
    y='Feature',
    orientation='h',
    color='Correlation',
    color_continuous_scale='Pinkyl',
    title='Correlation with Fraud Class'
)

fig.update_layout(
    xaxis_title='Correlation Value',
    yaxis_title='Feature',
    yaxis={'categoryorder': 'total ascending'},
    title_x=0.5,
    template='plotly_white'
)

fig.show()


# In[14]:


df


# ## groupby

# In[15]:


df.groupby("Time")["Class"].sum().reset_index()


# ## Feature Distributions

# In[16]:


plt.figure(figsize=(12, 8))
df.hist(figsize=(12, 8))
plt.tight_layout()
plt.show()


# ## Heatmap

# In[17]:


numeric_df = df.select_dtypes(include='number')

corr_matrix = numeric_df.corr()

fig = px.imshow(
    corr_matrix,
    text_auto=True,               
    color_continuous_scale='RdBu_r', 
    zmin=-1,
    zmax=1,
    aspect='auto',
    title='✨ Correlation Heatmap of Numeric Features (Credit Card Fraud)'
)

fig.update_layout(
    template='plotly_white',
    height=800
)

fig.show()


# ## MRP

# In[18]:


import plotly.express as px

fig = px.box(
    df,
    x='Class',        
    y='Amount',        
    color='Class',    
    color_discrete_map={0: 'teal', 1: 'pink'},  
    points="all",  
    title="Transaction Amount Distribution by Class"
)

fig.update_layout(
    xaxis_title="Class (0=Normal, 1=Fraud)",
    yaxis_title="Transaction Amount",
    template='plotly_white'
)

fig.show()


# ## barchart

# In[19]:


top_classes = df['Class'].value_counts().reset_index()
top_classes.columns = ['Class', 'Count']

fig = px.bar(
    top_classes,
    x='Count',
    y='Class',
    orientation='h',
    color='Class',
    color_discrete_map={0: 'teal', 1: 'pink'},
    title='Number of Transactions by Class'
)

fig.update_layout(
    height=400,
    yaxis={'categoryorder': 'total ascending'},
    xaxis_title='Number of Transactions',
    yaxis_title='Class',
    template='plotly_white'
)

fig.show()


# ## scatter

# In[20]:


df_sample = df.sample(n=5000, random_state=42)

fig = px.scatter(
    df_sample,
    x='Time',
    y='Amount',
    color='Class',
    color_discrete_map={0: 'teal', 1: 'pink'},
    hover_data=['V1', 'V2', 'V3', 'V4', 'V5'], 
    title='Transaction Amount vs Time by Class (Sample)'
)

fig.update_layout(
    xaxis_title='Time (seconds)',
    yaxis_title='Transaction Amount',
    template='plotly_white',
    height=600
)

fig.show()


# ## Bubble Scatter

# In[21]:


df_sample = df.sample(n=5000, random_state=42)

df_sample['V1_size'] = df_sample['V1'].abs() + 0.1  


fig = px.scatter(
    df_sample,
    x='Time',            
    y='Amount',         
    size='V1_size',      
    color='Class',      
    hover_data=['V1', 'V2', 'V3', 'V4', 'V5'],
    title='Transaction Amount vs Time by Class',
    size_max=60,
    color_discrete_map={0: 'teal', 1: 'pink'}
)

fig.update_layout(
    xaxis_title='Time (seconds)',
    yaxis_title='Transaction Amount',
    template='plotly_white',
    height=600
)

fig.show()



# ## plotly line

# In[22]:


df_sample = df

df_sample_sorted = df_sample.sort_values('Time')

df_smoothed = df_sample_sorted.groupby(['Class']).apply(
    lambda x: x.assign(
        Amount_Smooth = x['Amount'].rolling(window=50, min_periods=1).mean()
    )
).reset_index(drop=True)

fig = px.line(
    df_smoothed,
    x='Time',
    y='Amount_Smooth'
)

fig.update_layout(
    xaxis_title='Time (seconds)',
    yaxis_title='Transaction Amount (Smoothed)',
    template='plotly_white',
    height=600
)

fig.show()


# ## Pie Chart

# In[23]:


top_classes = df['Class'].value_counts().reset_index()
top_classes.columns = ['Class', 'Count']

fig = px.pie(
    top_classes,
    names='Class',
    values='Count',
    title='Distribution of Transactions by Class',
    color='Class',
    color_discrete_map={0: 'teal', 1: 'pink'}
)


pull = [0.1 if i == 0 else 0 for i in range(len(top_classes))]
fig.update_traces(textinfo='percent+label', pull=pull)

fig.update_layout(legend_title_text='Class')

fig.show()
# ==============================
# MACHINE LEARNING PART
# ==============================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

import joblib
joblib.dump(model, "models/fraud_model.pkl")

