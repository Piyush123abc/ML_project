"""
SVD Movie Recommender Engine
Implements: Sarwar et al. (2000) "Application of Dimensionality Reduction
            in Recommender System — A Case Study"
Dataset:    MovieLens ML-100k (943 users, 1682 movies, 100,000 ratings)
"""

import numpy as np
import pandas as pd
import json
import sys
import os
import time

DATA_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data', 'ml-100k')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'model')

# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────
def log(msg):
    print(json.dumps({"log": msg}), flush=True)

def load_ratings(filename='u.data'):
    """Load ratings: user_id | item_id | rating | timestamp (tab-separated)"""
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path, sep='\t', names=['user_id','item_id','rating','timestamp'])
    return df

def load_movies():
    """Load movie titles from u.item (pipe-separated)"""
    path = os.path.join(DATA_DIR, 'u.item')
    # Only first 2 cols needed: movie_id | title
    df = pd.read_csv(path, sep='|', encoding='latin-1', header=None,
                     usecols=[0, 1], names=['item_id', 'title'])
    return df

def load_users():
    """Load user demographics from u.user (pipe-separated)"""
    path = os.path.join(DATA_DIR, 'u.user')
    df = pd.read_csv(path, sep='|', names=['user_id','age','gender','occupation','zip'])
    return df

def load_genres():
    """Load genre list from u.genre"""
    path = os.path.join(DATA_DIR, 'u.genre')
    genres = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if '|' in line:
                genre_name = line.split('|')[0]
                if genre_name:
                    genres.append(genre_name)
    return genres

def build_matrix(df, n_users=943, n_items=1682):
    """Build the 943×1682 User-Item ratings matrix, unfilled = 0"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    for row in df.itertuples(index=False):
        u = int(row.user_id) - 1   # 0-indexed
        i = int(row.item_id) - 1
        R[u, i] = float(row.rating)
    return R

def power_iteration_svd(A, k, n_iter=40, seed=42):
    """
    Truncated SVD via power iteration (deflation method).
    Extracts top-k singular triplets from matrix A.
    Returns U (m×k), S (k,), Vt (k×n)
    Same algorithm described conceptually in Sarwar et al. (2000).
    """
    rng = np.random.default_rng(seed)
    m, n = A.shape
    U_cols, sigmas, Vt_rows = [], [], []
    Ar = A.astype(np.float64).copy()

    for i in range(k):
        v = rng.standard_normal(n)
        v /= (np.linalg.norm(v) + 1e-12)

        for _ in range(n_iter):
            u = Ar @ v
            sigma = np.linalg.norm(u)
            if sigma < 1e-12:
                break
            u /= sigma
            v = Ar.T @ u
            v_norm = np.linalg.norm(v)
            if v_norm < 1e-12:
                break
            v /= v_norm

        sigma = float(u @ Ar @ v)
        sig   = abs(sigma)
        U_cols.append(u)
        sigmas.append(sig)
        Vt_rows.append(v if sigma >= 0 else -v)

        # Deflate: remove this component
        Ar -= sig * np.outer(u, Vt_rows[-1])

        elapsed = round(time.time(), 1)
        log(f"  Extracted factor {i+1}/{k} | σ = {sig:.4f}")

    U  = np.column_stack(U_cols)       # (m, k)
    S  = np.array(sigmas)              # (k,)
    Vt = np.row_stack(Vt_rows)         # (k, n)
    return U, S, Vt


# ─────────────────────────────────────────────────────────
# COMMAND: explore
# ─────────────────────────────────────────────────────────
def explore():
    log("Loading MovieLens ML-100k dataset...")
    ratings_df = load_ratings('u.data')
    movies_df  = load_movies()
    users_df   = load_users()
    genres     = load_genres()

    n_users   = int(ratings_df['user_id'].nunique())
    n_movies  = int(ratings_df['item_id'].nunique())
    n_ratings = int(len(ratings_df))

    # Rating distribution
    dist = ratings_df['rating'].value_counts().sort_index()
    rating_dist = {str(int(k)): int(v) for k, v in dist.items()}

    # Sparsity
    total_possible = n_users * 1682
    sparsity = round(100.0 * (1 - n_ratings / total_possible), 4)

    # Ratings per user stats
    per_user = ratings_df.groupby('user_id')['rating'].count()
    avg_ratings_per_user = round(float(per_user.mean()), 2)
    min_ratings_per_user = int(per_user.min())
    max_ratings_per_user = int(per_user.max())

    # Ratings per movie stats
    per_movie = ratings_df.groupby('item_id')['rating'].count()
    avg_ratings_per_movie = round(float(per_movie.mean()), 2)

    # Top 20 most-rated movies
    top_counts = per_movie.nlargest(20)
    top_movies = []
    for item_id, cnt in top_counts.items():
        title_row = movies_df[movies_df['item_id'] == item_id]
        title = title_row.iloc[0]['title'] if not title_row.empty else f"Movie {item_id}"
        avg_r  = round(float(ratings_df[ratings_df['item_id'] == item_id]['rating'].mean()), 2)
        top_movies.append({"title": title, "num_ratings": int(cnt), "avg_rating": avg_r})

    # Genre breakdown (from u.item genre flags columns 5-23)
    items_full = pd.read_csv(os.path.join(DATA_DIR, 'u.item'), sep='|',
                             encoding='latin-1', header=None)
    genre_cols = list(range(5, 24))
    genre_counts = {}
    for j, col in enumerate(genre_cols):
        if j < len(genres):
            genre_counts[genres[j]] = int(items_full[col].sum())

    # Occupation breakdown
    occ_counts = users_df['occupation'].value_counts().head(10).to_dict()
    occ_counts = {str(k): int(v) for k, v in occ_counts.items()}

    # Gender split
    gender_counts = users_df['gender'].value_counts().to_dict()
    gender_counts = {str(k): int(v) for k, v in gender_counts.items()}

    # Age distribution
    age_bins = [0,18,25,35,45,55,100]
    age_labels = ['<18','18-24','25-34','35-44','45-54','55+']
    users_df['age_group'] = pd.cut(users_df['age'], bins=age_bins, labels=age_labels, right=False)
    age_dist = users_df['age_group'].value_counts().to_dict()
    age_dist = {str(k): int(v) for k, v in age_dist.items()}

    # Sample of the matrix (first 10 users × first 10 movies) for heatmap
    sample_df = ratings_df[
        ratings_df['user_id'].isin(range(1, 11)) &
        ratings_df['item_id'].isin(range(1, 11))
    ]
    sample_matrix = [[0]*10 for _ in range(10)]
    for row in sample_df.itertuples(index=False):
        u = int(row.user_id) - 1
        i = int(row.item_id) - 1
        if 0 <= u < 10 and 0 <= i < 10:
            sample_matrix[u][i] = int(row.rating)

    # Sample movie titles for heatmap header
    sample_movie_titles = []
    for mid in range(1, 11):
        row = movies_df[movies_df['item_id'] == mid]
        t = row.iloc[0]['title'] if not row.empty else f"Movie {mid}"
        # Shorten title
        sample_movie_titles.append(t[:20] + '…' if len(t) > 20 else t)

    result = {
        "n_users": n_users,
        "n_movies": n_movies,
        "n_ratings": n_ratings,
        "sparsity": sparsity,
        "rating_dist": rating_dist,
        "avg_ratings_per_user": avg_ratings_per_user,
        "min_ratings_per_user": min_ratings_per_user,
        "max_ratings_per_user": max_ratings_per_user,
        "avg_ratings_per_movie": avg_ratings_per_movie,
        "top_movies": top_movies,
        "genre_counts": genre_counts,
        "occupation_counts": occ_counts,
        "gender_counts": gender_counts,
        "age_dist": age_dist,
        "sample_matrix": sample_matrix,
        "sample_movie_titles": sample_movie_titles,
        "sample_user_labels": [f"User {i}" for i in range(1, 11)],
    }
    print(json.dumps(result))


# ─────────────────────────────────────────────────────────
# COMMAND: train
# ─────────────────────────────────────────────────────────
def train(k=20):
    k = int(k)
    log(f"Loading u1.base training split (80% of ML-100k)...")
    train_df = load_ratings('u1.base')
    movies_df = load_movies()

    log(f"Building 943 × 1682 User-Movie rating matrix...")
    R = build_matrix(train_df)

    rows, cols = R.shape
    density = round(100.0 * np.count_nonzero(R) / (rows * cols), 4)
    log(f"Matrix: {rows} users × {cols} movies | Density: {density}% | Starting SVD with k={k}...")

    t0 = time.time()
    U, S, Vt = power_iteration_svd(R, k)
    total_time = round(time.time() - t0, 2)

    log(f"SVD complete in {total_time}s — Saving model...")

    # Variance explained
    total_var   = float(np.sum(R.astype(np.float64) ** 2))
    explained   = float(np.sum(S ** 2))
    var_pct     = round(100.0 * explained / total_var, 2) if total_var > 0 else 0

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    np.save(os.path.join(MODEL_DIR, 'U.npy'),  U)
    np.save(os.path.join(MODEL_DIR, 'S.npy'),  S)
    np.save(os.path.join(MODEL_DIR, 'Vt.npy'), Vt)

    # Save column mean for prediction (mean-centered approach)
    col_means = np.true_divide(R.sum(0), np.maximum((R != 0).sum(0), 1))
    np.save(os.path.join(MODEL_DIR, 'col_means.npy'), col_means)

    # Reconstruct for preview: R_approx = U S Vt
    R_approx = U @ np.diag(S) @ Vt

    log("Model saved.")

    # Singular value stats
    sv_list = [round(float(s), 4) for s in S]

    result = {
        "matrix_shape": [rows, cols],
        "k": k,
        "singular_values": sv_list,
        "top_singular_values": sv_list[:10],   # first 10 for chart
        "variance_explained_pct": var_pct,
        "training_time_sec": total_time,
        "U_shape": list(U.shape),
        "S_shape": [len(S)],
        "Vt_shape": list(Vt.shape),
        "density": density,
    }
    print(json.dumps(result))


# ─────────────────────────────────────────────────────────
# COMMAND: evaluate
# ─────────────────────────────────────────────────────────
def evaluate(k=20):
    k = int(k)
    log(f"Loading saved model (k={k})...")

    U   = np.load(os.path.join(MODEL_DIR, 'U.npy'))
    S   = np.load(os.path.join(MODEL_DIR, 'S.npy'))
    Vt  = np.load(os.path.join(MODEL_DIR, 'Vt.npy'))
    col_means = np.load(os.path.join(MODEL_DIR, 'col_means.npy'))

    # Truncate to requested k if model has more
    actual_k = min(k, len(S))
    U  = U[:, :actual_k]
    S  = S[:actual_k]
    Vt = Vt[:actual_k, :]

    log(f"Loading u1.test (20% held-out set)...")
    test_df = load_ratings('u1.test')

    # Reconstruct rating matrix
    log("Reconstructing R̃ = U · Σ · Vᵀ ...")
    R_approx = U @ np.diag(S) @ Vt    # (943, 1682)

    # Evaluate on test set
    log("Computing MAE on test set...")
    errors_svd  = []
    errors_mean = []

    for row in test_df.itertuples(index=False):
        u = int(row.user_id) - 1
        i = int(row.item_id) - 1
        actual = float(row.rating)

        # SVD prediction — clip to [1,5]
        if 0 <= u < R_approx.shape[0] and 0 <= i < R_approx.shape[1]:
            pred_svd = float(np.clip(R_approx[u, i], 1.0, 5.0))
        else:
            pred_svd = 3.0  # global mean fallback

        # Baseline: column (movie) mean
        pred_mean = float(col_means[i]) if col_means[i] > 0 else 3.0

        errors_svd.append(abs(actual - pred_svd))
        errors_mean.append(abs(actual - pred_mean))

    mae_svd  = round(float(np.mean(errors_svd)),  4)
    mae_mean = round(float(np.mean(errors_mean)), 4)
    n_test   = len(errors_svd)

    # Error distribution
    svd_err_dist  = {}
    mean_err_dist = {}
    for threshold in [0.5, 1.0, 1.5, 2.0, 2.5]:
        key = str(threshold)
        svd_err_dist[key]  = round(100.0 * sum(e <= threshold for e in errors_svd) / n_test, 1)
        mean_err_dist[key] = round(100.0 * sum(e <= threshold for e in errors_mean) / n_test, 1)

    log(f"MAE (SVD k={actual_k}): {mae_svd} | MAE (Mean baseline): {mae_mean}")

    result = {
        "k": actual_k,
        "n_test": n_test,
        "mae_svd": mae_svd,
        "mae_mean_baseline": mae_mean,
        "improvement_pct": round(100.0 * (mae_mean - mae_svd) / mae_mean, 2),
        "svd_error_distribution": svd_err_dist,
        "mean_error_distribution": mean_err_dist,
    }
    print(json.dumps(result))


# ─────────────────────────────────────────────────────────
# COMMAND: mae_curve
# ─────────────────────────────────────────────────────────
def mae_curve():
    """Compute MAE for multiple k values to show the k vs MAE curve (paper Fig 3)."""
    log("Loading training data for MAE curve (u1.base/u1.test)...")
    train_df = load_ratings('u1.base')
    test_df  = load_ratings('u1.test')
    movies_df = load_movies()

    log("Building matrix from u1.base...")
    R_train = build_matrix(train_df)
    col_means = np.true_divide(R_train.sum(0), np.maximum((R_train != 0).sum(0), 1))

    # Baseline MAE (movie mean)
    errors_mean = []
    for row in test_df.itertuples(index=False):
        u = int(row.user_id) - 1
        i = int(row.item_id) - 1
        actual    = float(row.rating)
        pred_mean = float(col_means[i]) if col_means[i] > 0 else 3.0
        errors_mean.append(abs(actual - pred_mean))
    mae_baseline = round(float(np.mean(errors_mean)), 4)

    k_values = [5, 10, 20, 30, 40, 50]
    results_curve = []

    log(f"Running SVD for k = {k_values} ...")
    U_full, S_full, Vt_full = power_iteration_svd(R_train, k=max(k_values), n_iter=30)

    for k in k_values:
        Uk  = U_full[:, :k]
        Sk  = S_full[:k]
        Vtk = Vt_full[:k, :]
        R_approx = Uk @ np.diag(Sk) @ Vtk

        errors_svd = []
        for row in test_df.itertuples(index=False):
            u = int(row.user_id) - 1
            i = int(row.item_id) - 1
            actual   = float(row.rating)
            pred_svd = float(np.clip(R_approx[u, i], 1.0, 5.0))
            errors_svd.append(abs(actual - pred_svd))

        mae_k = round(float(np.mean(errors_svd)), 4)
        results_curve.append({"k": k, "mae": mae_k})
        log(f"  k={k} → MAE={mae_k}")

    result = {
        "mae_curve": results_curve,
        "mae_baseline": mae_baseline,
    }
    print(json.dumps(result))


# ─────────────────────────────────────────────────────────
# COMMAND: recommend
# ─────────────────────────────────────────────────────────
def recommend(movie_name, top_n=10):
    top_n = int(top_n)
    log("Loading model and movie data...")

    S   = np.load(os.path.join(MODEL_DIR, 'S.npy'))
    Vt  = np.load(os.path.join(MODEL_DIR, 'Vt.npy'))
    movies_df = load_movies()

    # Build weighted item vectors: each column of (Σ·Vᵀ) = item latent vector
    item_vectors = (np.diag(S) @ Vt).T    # shape: (1682, k)

    # Find query movie
    query = movie_name.lower().strip()
    mask  = movies_df['title'].str.lower().str.contains(query, na=False, regex=False)
    match = movies_df[mask]

    if match.empty:
        print(json.dumps({"error": f"Movie '{movie_name}' not found. Try a different title."}))
        return

    query_row = match.iloc[0]
    query_id  = int(query_row['item_id']) - 1   # 0-indexed

    if query_id >= len(item_vectors):
        print(json.dumps({"error": "Movie index out of range."}))
        return

    query_vec = item_vectors[query_id]   # (k,)
    query_norm = np.linalg.norm(query_vec)
    if query_norm < 1e-10:
        print(json.dumps({"error": f"'{query_row['title']}' has no latent representation (not enough ratings in training)."}))
        return

    # Cosine similarity
    norms = np.linalg.norm(item_vectors, axis=1)
    norms[norms < 1e-10] = 1e-10
    sims = (item_vectors @ query_vec) / (norms * query_norm)

    top_indices = np.argsort(sims)[::-1]
    recommendations = []

    for idx in top_indices:
        if idx == query_id:
            continue
        row = movies_df[movies_df['item_id'] == (idx + 1)]
        if row.empty:
            continue
        title = str(row.iloc[0]['title'])
        # Top latent factors contributing to similarity
        contrib = np.abs(query_vec * item_vectors[idx])
        top_factors = np.argsort(contrib)[::-1][:5].tolist()
        recommendations.append({
            "title":       title,
            "similarity":  round(float(sims[idx]), 4),
            "top_factors": top_factors,
            "item_id":     int(idx + 1),
        })
        if len(recommendations) >= top_n:
            break

    query_info = {
        "title":         str(query_row['title']),
        "item_id":       int(query_row['item_id']),
        "latent_vector": [round(float(x), 4) for x in query_vec[:8]],
    }

    print(json.dumps({"query": query_info, "recommendations": recommendations}))


# ─────────────────────────────────────────────────────────
# COMMAND: get_movie_list
# ─────────────────────────────────────────────────────────
def get_movie_list():
    movies_df = load_movies()
    titles = movies_df['title'].dropna().tolist()
    print(json.dumps({"movie_list": titles}))


# ─────────────────────────────────────────────────────────
# COMMAND: recommend_multi
# ─────────────────────────────────────────────────────────
def recommend_multi(movies_str, top_n=12):
    """
    Takes a pipe-separated string of movie names, averages their latent
    vectors in the SVD item space, and returns top-N recommendations
    excluding the query movies themselves.
    """
    top_n = int(top_n)
    log("Loading model and movie data...")

    S  = np.load(os.path.join(MODEL_DIR, 'S.npy'))
    Vt = np.load(os.path.join(MODEL_DIR, 'Vt.npy'))
    movies_df = load_movies()

    # Build weighted item vectors: (Σ·Vᵀ).T → shape (1682, k)
    item_vectors = (np.diag(S) @ Vt).T

    queries = [m.strip() for m in movies_str.split('|') if m.strip()]
    if not queries:
        print(json.dumps({"error": "No movie names provided."}))
        return

    found_ids   = []   # 0-indexed
    found_info  = []   # {title, item_id, latent_vector}
    not_found   = []

    for qname in queries:
        q = qname.lower()
        mask  = movies_df['title'].str.lower().str.contains(q, na=False, regex=False)
        match = movies_df[mask]
        if match.empty:
            not_found.append(qname)
            continue
        row     = match.iloc[0]
        idx     = int(row['item_id']) - 1   # 0-indexed
        if idx >= len(item_vectors):
            not_found.append(qname)
            continue
        vec  = item_vectors[idx]
        norm = np.linalg.norm(vec)
        if norm < 1e-10:
            not_found.append(qname)
            continue
        found_ids.append(idx)
        found_info.append({
            "title":         str(row['title']),
            "item_id":       int(row['item_id']),
            "latent_vector": [round(float(x), 4) for x in vec[:8]],
        })

    if not found_ids:
        print(json.dumps({"error": f"None of the provided movies were found: {queries}"}))
        return

    # Average latent vectors of all found movies
    vecs      = np.array([item_vectors[i] for i in found_ids])
    avg_vec   = vecs.mean(axis=0)
    avg_norm  = np.linalg.norm(avg_vec)
    if avg_norm < 1e-10:
        print(json.dumps({"error": "Combined latent vector is zero — movies may have too few ratings."}))
        return

    # Cosine similarity of avg_vec against all items
    norms = np.linalg.norm(item_vectors, axis=1)
    norms[norms < 1e-10] = 1e-10
    sims  = (item_vectors @ avg_vec) / (norms * avg_norm)

    exclude = set(found_ids)
    top_indices = np.argsort(sims)[::-1]
    recommendations = []

    for idx in top_indices:
        if idx in exclude:
            continue
        row = movies_df[movies_df['item_id'] == (idx + 1)]
        if row.empty:
            continue
        title = str(row.iloc[0]['title'])
        contrib     = np.abs(avg_vec * item_vectors[idx])
        top_factors = np.argsort(contrib)[::-1][:5].tolist()
        recommendations.append({
            "title":       title,
            "similarity":  round(float(sims[idx]), 4),
            "top_factors": top_factors,
            "item_id":     int(idx + 1),
        })
        if len(recommendations) >= top_n:
            break

    print(json.dumps({
        "queries":         found_info,
        "not_found":       not_found,
        "avg_vector":      [round(float(x), 4) for x in avg_vec[:8]],
        "recommendations": recommendations,
    }))


# ─────────────────────────────────────────────────────────
# COMMAND: get_demo_sets
# ─────────────────────────────────────────────────────────
def get_demo_sets():
    """Return a set of curated demo movie groups for quick demos."""
    demo_sets = [
        {
            "label": "🚀 Sci-Fi Classics",
            "movies": ["Star Wars (1977)", "Return of the Jedi (1983)", "2001: A Space Odyssey (1968)", "Alien (1979)", "Blade Runner (1982)"]
        },
        {
            "label": "😂 Comedy Hits",
            "movies": ["Home Alone (1990)", "Mrs. Doubtfire (1993)", "Groundhog Day (1993)", "Ace Ventura: Pet Detective (1994)", "The Mask (1994)"]
        },
        {
            "label": "🎭 Drama Masterpieces",
            "movies": ["Schindler's List (1993)", "Forrest Gump (1994)", "The Shawshank Redemption (1994)", "Pulp Fiction (1994)", "Good Will Hunting (1997)"]
        },
        {
            "label": "💥 Action Blockbusters",
            "movies": ["Die Hard (1988)", "Terminator 2: Judgment Day (1991)", "Speed (1994)", "True Lies (1994)", "The Rock (1996)"]
        },
        {
            "label": "😱 Horror & Thriller",
            "movies": ["Silence of the Lambs, The (1991)", "Seven (Se7en) (1995)", "Usual Suspects, The (1995)", "Fargo (1996)", "Scream (1996)"]
        },
        {
            "label": "🏆 Oscar Winners",
            "movies": ["Braveheart (1995)", "Toy Story (1995)", "Titanic (1997)", "Jerry Maguire (1996)", "As Good As It Gets (1997)"]
        }
    ]
    print(json.dumps({"demo_sets": demo_sets}))


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────
# COMMAND: deep_analysis
# ─────────────────────────────────────────────────────────
def deep_analysis():
    """Extra analysis: power user stats, per-genre avg rating, rating per-year breakdown."""
    log("Running deep analysis...")
    ratings_df = load_ratings('u.data')
    movies_df  = load_movies()
    users_df   = load_users()

    # Load full u.item for genre flags
    items_full = pd.read_csv(os.path.join(DATA_DIR, 'u.item'), sep='|',
                             encoding='latin-1', header=None)
    genres = load_genres()
    genre_cols = list(range(5, 24))

    # --- Ratings per user distribution (buckets) ---
    per_user = ratings_df.groupby('user_id')['rating'].count()
    buckets = [0, 20, 50, 100, 200, 500, 9999]
    bucket_labels = ['20-50', '50-100', '100-200', '200-500', '500+', '1000+']
    user_bucket_counts = {}
    prev = buckets[0]
    for label, threshold in zip(bucket_labels, buckets[1:]):
        cnt = int(((per_user > prev) & (per_user <= threshold)).sum())
        user_bucket_counts[label] = cnt
        prev = threshold

    # --- Ratings per movie distribution ---
    per_movie = ratings_df.groupby('item_id')['rating'].count()
    movie_bucket_labels = ['1-5', '6-20', '21-50', '51-100', '100-200', '200+']
    movie_buckets = [0, 5, 20, 50, 100, 200, 9999]
    movie_bucket_counts = {}
    prev = movie_buckets[0]
    for label, threshold in zip(movie_bucket_labels, movie_buckets[1:]):
        cnt = int(((per_movie > prev) & (per_movie <= threshold)).sum())
        movie_bucket_counts[label] = cnt
        prev = threshold

    # --- Per-genre average rating ---
    merged = ratings_df.merge(items_full[[0] + genre_cols], left_on='item_id', right_on=0, how='left')
    genre_avg_ratings = {}
    for j, col in enumerate(genre_cols):
        if j < len(genres):
            sub = merged[merged[col] == 1]['rating']
            if len(sub) > 0:
                genre_avg_ratings[genres[j]] = round(float(sub.mean()), 3)

    # --- Timestamp: ratings over time (year) ---
    ratings_df['year'] = pd.to_datetime(ratings_df['timestamp'], unit='s').dt.year
    ratings_by_year = ratings_df.groupby('year')['rating'].count().to_dict()
    ratings_by_year = {str(int(k)): int(v) for k, v in ratings_by_year.items()}

    # --- Avg rating over time ---
    avg_by_year = ratings_df.groupby('year')['rating'].mean().round(3).to_dict()
    avg_by_year = {str(int(k)): round(float(v), 3) for k, v in avg_by_year.items()}

    # --- Top 5 power users ---
    top_users_ids = per_user.nlargest(5).index.tolist()
    power_users = []
    for uid in top_users_ids:
        row = users_df[users_df['user_id'] == uid]
        info = {}
        if not row.empty:
            info = {'user_id': int(uid), 'age': int(row.iloc[0]['age']),
                    'gender': str(row.iloc[0]['gender']), 'occupation': str(row.iloc[0]['occupation']),
                    'n_ratings': int(per_user[uid])}
        power_users.append(info)

    # --- Coldstart analysis: movies with < 5 ratings ---
    cold_movies = int((per_movie < 5).sum())
    cold_users  = int((per_user < 10).sum())

    result = {
        'user_bucket_counts':   user_bucket_counts,
        'movie_bucket_counts':  movie_bucket_counts,
        'genre_avg_ratings':    genre_avg_ratings,
        'ratings_by_year':      ratings_by_year,
        'avg_rating_by_year':   avg_by_year,
        'power_users':          power_users,
        'cold_start_movies':    cold_movies,
        'cold_start_users':     cold_users,
        'global_avg_rating':    round(float(ratings_df['rating'].mean()), 4),
        'global_std_rating':    round(float(ratings_df['rating'].std()), 4),
    }
    print(json.dumps(result))


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''

    if cmd == 'explore':
        explore()
    elif cmd == 'deep_analysis':
        deep_analysis()
    elif cmd == 'train':
        k = sys.argv[2] if len(sys.argv) > 2 else 20
        train(k)
    elif cmd == 'evaluate':
        k = sys.argv[2] if len(sys.argv) > 2 else 20
        evaluate(k)
    elif cmd == 'mae_curve':
        mae_curve()
    elif cmd == 'recommend':
        movie = sys.argv[2] if len(sys.argv) > 2 else 'Star Wars'
        top_n = sys.argv[3] if len(sys.argv) > 3 else 10
        recommend(movie, top_n)
    elif cmd == 'recommend_multi':
        movies_str = sys.argv[2] if len(sys.argv) > 2 else 'Star Wars'
        top_n      = sys.argv[3] if len(sys.argv) > 3 else 12
        recommend_multi(movies_str, top_n)
    elif cmd == 'get_movie_list':
        get_movie_list()
    elif cmd == 'get_demo_sets':
        get_demo_sets()
    else:
        print(json.dumps({"error": f"Unknown command: '{cmd}'"}))