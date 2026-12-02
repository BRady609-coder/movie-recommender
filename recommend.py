import numpy as np
import pandas as pd

ratings = pd.read_csv("data/raw/ml-latest-small/ratings.csv")
movies = pd.read_csv("data/raw/ml-latest-small/movies.csv")
title = movies.set_index("movieId")["title"]

rng = np.random.default_rng(42)
ratings = ratings.copy()
ratings["rand"] = rng.random(len(ratings))
ratings["pct"] = ratings.groupby("userId")["rand"].rank(method="first", pct=True)
test = ratings[ratings["pct"] <= 0.2].copy()
train = ratings[ratings["pct"] > 0.2].copy()

users = sorted(ratings.userId.unique())
movie_ids = sorted(ratings.movieId.unique())
u_index = {u: i for i, u in enumerate(users)}
m_index = {m: i for i, m in enumerate(movie_ids)}

R = np.zeros((len(users), len(movie_ids)), dtype=np.float32)
seen = np.zeros_like(R)
for u, m, r in zip(train.userId, train.movieId, train.rating):
    R[u_index[u], m_index[m]] = r
    seen[u_index[u], m_index[m]] = 1

counts = seen.sum(axis=1)
global_mean = float(train.rating.mean())
user_means = np.divide(
    R.sum(axis=1), counts, out=np.full(len(users), global_mean), where=counts > 0
)
centered = (R - user_means[:, None]) * seen

norms = np.linalg.norm(centered, axis=1)
norms[norms == 0] = 1
sim = (centered / norms[:, None]) @ (centered / norms[:, None]).T
np.fill_diagonal(sim, 0)
overlap = seen @ seen.T
sim[overlap < 5] = 0
sim[sim < 0] = 0

numer = sim @ centered
denom = sim @ seen

ui = test.userId.map(u_index).to_numpy()
mi = test.movieId.map(m_index).to_numpy()
d = denom[ui, mi]
neighbour = d > 0
pred = user_means[ui].copy()
pred[neighbour] += numer[ui[neighbour], mi[neighbour]] / d[neighbour]
pred = np.clip(pred, 0.5, 5)
y = test.rating.to_numpy()

user_mean_map = train.groupby("userId").rating.mean()
movie_mean_map = train.groupby("movieId").rating.mean()
base = (
    test.userId.map(user_mean_map).fillna(global_mean)
    + test.movieId.map(movie_mean_map).fillna(global_mean)
    - global_mean
).to_numpy()
base = np.clip(base, 0.5, 5)

def rank_score(scores):
    tmp = test[["userId"]].copy()
    tmp["rating"] = y
    tmp["pred"] = scores
    wins = total = 0
    for _, g in tmp.groupby("userId"):
        r = g.rating.to_numpy()
        p = g.pred.to_numpy()
        dr = r[:, None] - r[None, :]
        dp = p[:, None] - p[None, :]
        mask = np.triu(np.abs(dr) >= 0.5, 1)
        total += int(mask.sum())
        wins += int(((dp * np.sign(dr) > 0) & mask).sum())
    return wins / total

print(f"Train {len(train):,}   Test {len(test):,}")
print(f"Used a similar person on {neighbour.mean():.0%} of held-out ratings")
print()
print(f"person + movie     off by {np.mean(np.abs(y - base)):.2f} stars")
print(f"                   ranks the better film first {rank_score(base):.0%} of the time")
print(f"similar people     off by {np.mean(np.abs(y - pred)):.2f} stars")
print(f"                   ranks the better film first {rank_score(pred):.0%} of the time")

rated = train.groupby("movieId").size()
counts_by_user = train.groupby("userId").size()
who = int((counts_by_user - counts_by_user.median()).abs().idxmin())
row = u_index[who]
already = set(train.loc[train.userId == who, "movieId"])

def picks(min_ratings):
    chosen = []
    for movie_id in movie_ids:
        if movie_id in already or denom[row, m_index[movie_id]] <= 0:
            continue
        if rated.get(movie_id, 0) < min_ratings:
            continue
        score = user_means[row] + numer[row, m_index[movie_id]] / denom[row, m_index[movie_id]]
        chosen.append((float(np.clip(score, 0.5, 5)), int(rated[movie_id]), movie_id))
    return sorted(chosen, reverse=True)[:8]

print(f"\nPerson {who} has rated {len(already)} films in the training half.")
print("No popularity check:")
for score, n, movie_id in picks(1):
    print(f"  {score:.2f}  {n:4} ratings  {title.get(movie_id, movie_id)}")
print("\nOnly films with at least 50 ratings:")
for score, n, movie_id in picks(50):
    print(f"  {score:.2f}  {n:4} ratings  {title.get(movie_id, movie_id)}")