\# Movie recommendations from similar people



Predict how a person would rate a film they have not seen, using the MovieLens small set: 100,836 ratings of 9,724 films by 610 people. About 98% of person–film pairs have no rating.



\## Result



20% of each person's ratings were hidden. The model never saw those scores.



| Guess | Stars off | Better film ranked first |

|---|---:|---:|

| Person + movie average | 0.69 | 67% |

| People with similar taste | 0.67 | 69% |



A similar person was available for 95% of the hidden ratings. The gain is small. Knowing the film's average already ranks the better film first 67% of the time, against 50% for a coin flip.



\## Why the film list needed a second rule



For person 75, who had rated 56 films in the training half, the raw top of the list was all scored 5.00. Most of those films had 2–5 ratings. One agreeing 5, with nobody disagreeing, is enough to float an obscure film to the top.



Keeping only films with at least 50 ratings:



| Predicted | Ratings | Film |

|---:|---:|---|

| 4.12 | 50 | 12 Angry Men (1957) |

| 3.99 | 115 | The Dark Knight (2008) |

| 3.98 | 166 | The Usual Suspects (1995) |

| 3.96 | 63 | The Good, the Bad and the Ugly (1966) |

| 3.95 | 148 | The Lord of the Rings: The Two Towers (2002) |

| 3.94 | 79 | Dr. Strangelove (1964) |

| 3.93 | 69 | Spirited Away (2001) |

| 3.93 | 73 | Inglourious Basterds (2009) |



The ranking model is the same. The list is usable because films almost nobody has rated were removed. Two people have to overlap on at least 5 films before one can count as similar.



\## How it works



Each person's ratings are shifted by their own usual score, so a generous rater and a harsh one can still match. Similarity is the cosine of those shifts. A hidden rating is that person's usual score plus the weighted average of how similar people scored the film, after their own usual scores are removed.



\## Data



MovieLens small, from GroupLens. Harper and Konstan, 2015, \*The MovieLens Datasets: History and Context\*. The raw files are not in this repo.



The official zip is `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip`. On this machine that host failed a Windows certificate check, so the files were taken from a public copy of the same dataset:



```bat

mkdir data\\raw\\ml-latest-small

curl -L -o data\\raw\\ml-latest-small\\ratings.csv "https://raw.githubusercontent.com/smanihwr/ml-latest-small/master/ratings.csv"

curl -L -o data\\raw\\ml-latest-small\\movies.csv "https://raw.githubusercontent.com/smanihwr/ml-latest-small/master/movies.csv"

