
# coding: utf-8

# In[9]:


import pandas as pd
import joblib
from collections import Counter
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import VotingClassifier


# In[10]:


data=pd.read_csv("phishing.csv")
data.head()


# In[11]:


df=data.iloc[:,:]
df.head()


# In[12]:


x=df.iloc[:,:-1]
y=df.iloc[:,-1:]


# In[13]:


Counter(y["class"])


# In[14]:


ros = RandomOverSampler(random_state=42)
X_res, y_res = ros.fit_resample(x, y)


# In[15]:


Counter(y_res["class"])


# In[16]:


x_train,x_test,y_train,y_test=train_test_split(X_res,y_res,test_size=0.2)


# In[17]:


clf_dt = DecisionTreeClassifier(random_state=0)
clf_svm = SVC(probability=True)
clf_rf=RandomForestClassifier()
clf_vc=VotingClassifier(estimators=[('DT', clf_dt), ('SVC', clf_svm), ('RF', clf_rf)], voting='soft')


# In[18]:


clf_dt.fit(x_train,y_train)
clf_svm.fit(x_train,y_train)
clf_rf.fit(x_train,y_train)
clf_vc.fit(x_train,y_train)


# In[19]:


y_pred_dt=clf_dt.predict(x_test)
y_pred_svm=clf_svm.predict(x_test)
y_pred_rf=clf_rf.predict(x_test)
y_pred_vc=clf_vc.predict(x_test)


# In[20]:


from sklearn.metrics import classification_report,accuracy_score,confusion_matrix


# In[21]:


print("\nDecision Tree Classifiction Report\n",classification_report(y_test,y_pred_dt))
print("\nSVM Classifiction Report\n",classification_report(y_test,y_pred_svm))
print("\nRandom Forest Classifiction Report\n",classification_report(y_test,y_pred_rf))
print("\nVotting Classifiction Repport\n",classification_report(y_test,y_pred_vc))


# In[22]:


print("\nDecision Tree accuracy:\n",accuracy_score(y_test,y_pred_dt))
print("\nSVM Classifiction accuracy:\n",accuracy_score(y_test,y_pred_svm))
print("\nRandom Forest Classifictionaccuracy:\n",accuracy_score(y_test,y_pred_rf))
print("\nVotting Classifiction accuracy:\n",accuracy_score(y_test,y_pred_vc))


# In[23]:


print("\nDecision Tree Confusion Matrix:\n",confusion_matrix(y_test,y_pred_dt))
print("\nSVM Classifiction Confusion Matrix:\n",confusion_matrix(y_test,y_pred_svm))
print("\nRandom Forest Classifiction Confusion Matrix:\n",confusion_matrix(y_test,y_pred_rf))
print("\nVotting Classifiction Confusion Matrix:\n",confusion_matrix(y_test,y_pred_vc))


# In[24]:


joblib.dump(clf_dt,"model_dt.joblib")
joblib.dump(clf_svm,"model_svm.joblib")
joblib.dump(clf_rf,"model_rf.joblib")
joblib.dump(clf_vc,"model_vc.joblib")

