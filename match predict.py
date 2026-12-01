#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")


# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\matches.csv")
df.head()


# In[4]:


df.shape


# In[5]:


df.info()


# In[6]:


df.describe()


# In[9]:


sns.histplot(df["player_of_match"])


# sns.boxplot(x="target_overs",y="target_runs",data=df)

# In[12]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="result_margin",
           y="target_runs")
plt.title("match prediction")
plt.xlabel("result_margin")
plt.ylabel("target_runs")
plt.show()


# In[17]:


sns.countplot(x=df["result_margin"])


# In[22]:


sns.heatmap(df[["target_overs"]], annot=True, cmap="pink")
plt.show()


# In[23]:


sns.violinplot(data=df, y="target_overs")
plt.show()


# In[24]:


sns.scatterplot(data=df, x="target_overs", y="target_runs")
plt.show()


# In[25]:


sns.lineplot(data=df, x="target_overs", y="target_runs")
plt.show()


# sns.barplot(data=df, x="target_overs", y="target_runs")
# plt.show()

# In[27]:


sns.pairplot(df)
plt.show()


# In[ ]:




