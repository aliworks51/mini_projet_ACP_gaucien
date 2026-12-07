#!/usr/bin/env python
# coding: utf-8

# ## LOT 1 — Préparation du jeu de données Digits
# **Étape 1 — Charger le dataset Digits et verrification**

# In[21]:


from sklearn.datasets import load_digits
import numpy as np
digits = load_digits()

X = digits.data
y = digits.target

print("Dimensions de X :", X.shape)
print("Dimensions de y :", y.shape)
print("Classes :", digits.target_names)


# **Verification des valeurs manquantes:**

# In[22]:


print("Nombre de valeurs manquantes :", np.isnan(X).sum())


# **verification desequilibre de dataset**

# In[23]:


classes, counts = np.unique(y, return_counts=True)
for classe, count in zip(classes, counts):
    print(f"Classe {classe} : {count} images")


# **Étape 2 — Examiner les images**

# In[24]:


image = X[0].reshape(8, 8)
print(image)


# In[25]:


import matplotlib.pyplot as plt

plt.imshow(image, cmap="gray_r")
plt.title(f"Chiffre : {y[0]}")
plt.axis("off")
plt.show()


# **Étape 3 — Examiner les valeurs des pixels**

# In[26]:


print("Minimum :", X.min())
print("Maximum :", X.max())
print("Moyenne :", X.mean())
print("Écart-type :", X.std())


# **Étape 4 — Identifier les pixels constants**

# In[27]:


variance = np.var(X, axis=0)
pixels_constants = np.where(variance == 0)[0]
print("Nombre de pixels constants :", len(pixels_constants))
print("Indices :", pixels_constants)


# **Étape 5 — Séparer Train et Test**

# In[28]:


from sklearn.model_selection import train_test_split


# In[29]:


X_train,X_temp,y_train,y_temp=train_test_split(X,y,train_size=0.8,random_state=42,stratify=y)


# In[30]:


X_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,train_size=0.5, random_state=42,stratify=y_temp)


# In[31]:


print(X_train.shape)
print(X_val.shape)
print(X_test.shape)


# **Étape 6 — Centrer les données**

# In[32]:


mu = np.mean(X_train, axis=0)
X_train_center = X_train - mu
X_val_center = X_val - mu
X_test_center = X_test - mu


# In[33]:


print("Moyenne avant centrage :", X_train.mean().round(2))
print("Moyenne après centrage :", X_train_center.mean().round(2))


# **Étape 7 — Étudier la standardisation**

# In[34]:


sigma = np.std(X_train, axis=0)
sigma_safe = np.where(sigma == 0, 1, sigma)
X_train_std = (X_train - mu) / sigma_safe
X_val_std = (X_val - mu) / sigma_safe
X_test_std = (X_test - mu) / sigma_safe


# In[35]:


print("Shape :", X_train_std.shape)
print("Moyenne globale :", X_train_std.mean())
print("Écart-type global :", X_train_std.std())

mask = sigma > 0

print("Moyennes par pixel :",
      X_train_std.mean(axis=0)[mask][:6])

print("Écarts-types par pixel :",
      X_train_std.std(axis=0)[mask][:5])


#  ## comparaison entre centrage et standaisation

# le centrage modifie uniquement la position des données,
# tandis que la standardisation modifie leur position et leur échelle.

# ## sauvegarder des parametres

# In[36]:


np.savez_compressed(
    "digits_preprocessed.npz",

    X_train_std=X_train_std,
    X_val_std=X_val_std,
    X_test_std=X_test_std,

    y_train=y_train,
    y_val=y_val,
    y_test=y_test,

    mu=mu,
    sigma=sigma_safe
)

print("Preprocessing sauvegardé avec succès !")


# In[ ]:




