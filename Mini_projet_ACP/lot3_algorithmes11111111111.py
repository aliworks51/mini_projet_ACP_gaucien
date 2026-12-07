#!/usr/bin/env python
# coding: utf-8

# In[6]:


import numpy as np
# chargement des parametres
data = np.load("digits_preprocessed.npz")

X_train_std = data["X_train_std"]
X_val_std = data["X_val_std"]
X_test_std = data["X_test_std"]

y_train_std = data["y_train"]
y_val_std = data["y_val"]
y_test_std = data["y_test"]

print("Train :", X_train_std.shape)
print("Validation :", X_val_std.shape)
print("Test :", X_test_std.shape)

# ACP derict 
def acp_directe_fit(X_train_std, q):

    n, d = X_train_std.shape

    # 1. Calcul de la moyenne des donnees standardisees
    mean = np.mean(X_train_std, axis=0)

    # 2. Centrage
    X_centered = X_train_std - mean

    # 3. Matrice de covariance
    S = (X_centered.T @ X_centered) / (n - 1)

    # 4. Diagonalisation
    eigenvalues, eigenvectors = np.linalg.eigh(S)

    # 5. Tri decroissant
    indices = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[indices]
    eigenvectors = eigenvectors[:, indices]

    # 6. Selection des q composantes
    V = eigenvectors[:, :q]
    selected_eigenvalues = eigenvalues[:q]

    return {
        "mean": mean,
        "components": V,
        "eigenvalues": selected_eigenvalues,
        "all_eigenvalues": eigenvalues
    }


# ==========================================
# 2. TRANSFORMATION
# ==========================================

def acp_directe_transform(X_std, model):

    X_centered = X_std - model["mean"]

    Z = X_centered @ model["components"]

    return Z


# ==========================================
# 3. RECONSTRUCTION
# ==========================================

def acp_directe_reconstruction(Z, model):

    X_reconstructed = (
        Z @ model["components"].T + model["mean"]
    )

    return X_reconstructed


# In[7]:


def acp_iterative_fit(
    X_train_std,
    q,
    max_iter=1000,
    tol=1e-8,
    seed=42
):
    """
    ACP iterative par iteration de sous-espace.
    Les donnees sont deja standardisees.
    """

    n, d = X_train_std.shape

    # 1. Centrage des donnees standardisees
    mean = np.mean(X_train_std, axis=0)
    X_centered = X_train_std - mean

    # 2. Matrice de covariance
    S = (X_centered.T @ X_centered) / (n - 1)

    # 3. Initialisation aleatoire
    rng = np.random.default_rng(seed)
    Q = rng.normal(size=(d, q))

    # Orthogonalisation initiale
    Q, _ = np.linalg.qr(Q)

    # 4. Iteration de sous-espace
    for iteration in range(max_iter):

        Y = S @ Q

        Q_new, _ = np.linalg.qr(Y)

        # Mesure de convergence entre les sous-espaces
        difference = np.linalg.norm(
            Q_new @ Q_new.T - Q @ Q.T,
            ord="fro"
        )

        Q = Q_new

        if difference < tol:
            break

    # 5. Diagonalisation dans le sous-espace
    B = Q.T @ S @ Q

    values, vectors = np.linalg.eigh(B)

    # Tri decroissant
    indices = np.argsort(values)[::-1]

    values = values[indices]
    vectors = vectors[:, indices]

    # Vecteurs propres approches
    components = Q @ vectors

    return {
        "mean": mean,
        "components": components,
        "eigenvalues": values,
        "n_iterations": iteration + 1,
        "converged": difference < tol
    }


# ==========================================
# TRANSFORMATION
# ==========================================

def acp_iterative_transform(X_std, model):

    X_centered = X_std - model["mean"]

    Z = X_centered @ model["components"]

    return Z


# ==========================================
# RECONSTRUCTION
# ==========================================

def acp_iterative_reconstruction(Z, model):

    X_reconstructed = (
        Z @ model["components"].T + model["mean"]
    )

    return X_reconstructed


# In[4]:


# ==========================================
# 3. PROJECTION GAUSSIENNE
# ==========================================

def projection_gaussienne_fit(d, q, seed=42):
    """
    Génère une matrice de projection gaussienne R.
    Chaque coefficient suit N(0, 1/q).
    """

    if not (1 <= q <= d):
        raise ValueError("q doit être compris entre 1 et d.")

    rng = np.random.default_rng(seed)

    R = rng.normal(
        loc=0,
        scale=1 / np.sqrt(q),
        size=(d, q)
    )

    return {
        "R": R,
        "q": q,
        "seed": seed
    }


def projection_gaussienne_transform(X, model):
    """
    Projette les données dans un espace de dimension q.
    """

    Z = X @ model["R"]

    return Z


def repetitions_gaussiennes(X, q, seeds):
    """
    Répète les projections gaussiennes avec plusieurs graines.
    """

    resultats = {}

    for seed in seeds:

        model = projection_gaussienne_fit(
            d=X.shape[1],
            q=q,
            seed=seed
        )

        Z = projection_gaussienne_transform(X, model)

        resultats[seed] = Z

    return resultats


# In[ ]:




