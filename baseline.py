import numpy as np
import pandas as pd

ratings = pd.read_csv("data/raw/ml-latest-small/ratings.csv")

rng = np.random.default_rng(42)
ratings = ratings.copy()
ratings["rand"] = rng.random(len(ratings))
ratings["pct"] = ratings.groupby("userId")["rand"].rank(method="first", pct=True)
test = ratings[ratings["pct"] <= 0.2].copy()
train = ratings[ratings["pct"] > 0.2].copy()
print(f"Train {len(train):,}   Test {len(test):,}")

global_mean = float(train.rating.mean())
user_mean = train.groupby("userId").rating.mean()
movie_mean = train.groupby("movieId").rating.mean()
y = test.rating.to_numpy()

guesses = {
    "everyone's average": np.full(len(test), global_mean),
    "that person's usual score": test.userId.map(user_mean).fillna(global_mean).to_numpy(),
    "that movie's average": test.movieId.map(movie_mean).fillna(global_mean).to_numpy(),
}
guesses["person + movie"] = (
    guesses["that person's usual score"]
    + guesses["that movie's average"]
    - global_mean
)

def rank_score(pred):
    tmp = test[["userId", "rating"]].copy()
    tmp["pred"] = pred
    wins = total = 0
    for _, g in tmp.groupby("userId"):
        r = g.rating.to_numpy()
        p = g.pred.to_numpy()
        if np.allclose(p, p[0]):
            continue
        dr = r[:, None] - r[None, :]
        dp = p[:, None] - p[None, :]
        mask = np.triu(np.abs(dr) >= 0.5, 1)
        total += int(mask.sum())
        wins += int(((dp * np.sign(dr) > 0) & mask).sum())
    return None if total == 0 else wins / total

print()
for name, pred in guesses.items():
    pred = np.clip(pred, 0.5, 5)
    err = np.mean(np.abs(y - pred))
    rank = rank_score(pred)
    if rank is None:
        extra = "same score for every film, so it cannot rank them"
    else:
        extra = f"ranks the better film first {rank:.0%} of the time"
    print(f"{name:28} off by {err:.2f} stars")
    print(f"{'':28} {extra}")