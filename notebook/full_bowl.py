# %% [markdown]
# # Full Bowl: can one payment feed a rescue pet until it is adopted?
# Supporters fill one pet's food bowl. Once it is full, the pet is fed until adoption, for up to 100 days. Money left by quick adoptions feeds pets that wait longer.
#
# The price has to be set **before** anyone knows how long the pet will wait. This notebook builds that price from PetFinder.my listings and tests whether the fund runs out.
#
# Data credit: PetFinder.my. No raw listings are shown or exported here.
# %%
import warnings; warnings.filterwarnings('ignore')
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
R = '/kaggle/input/competitions/petfinder-ai-fur-good/petfinder-adoption-prediction/'
t = pd.read_csv(R + 'train/train.csv')
print(len(t), 'listings from', t.RescuerID.nunique(), 'rescuers;', f'{(t.AdoptionSpeed == 4).mean():.0%} not adopted after 100 days')
# %% [markdown]
# ## 1. What we forecast
# The data gives waiting time in ranges, so each range gets a middle value in days. The promise stops at day 100, so "not adopted after 100 days" costs exactly 100 days. Section 5 checks what happens if the middle values are wrong.
#
# Each listing is treated as one pet.
# %%
MID = {0: 0, 1: 4, 2: 19, 3: 60, 4: 100}
y = t.AdoptionSpeed.map(MID).astype(float).values
groups = t.RescuerID.values
# %% [markdown]
# ## 2. Only facts a rescuer cannot gain from making worse
# A longer forecast means a higher price. If photos or text changed the price, a worse listing would earn more. So we leave out photos, description, adoption fee, name, group size and number of listings.
#
# "Not sure" about sterilisation counts as "no". In an earlier version it raised the price, which anyone could have used. In the app, sterilised or injured pets need a vet paper.
# %%
kind = t.Type.map({1: 'dog', 2: 'cat'})
band = pd.cut(t.Age, [-1, 2, 5, 11, 35, 83, 999], labels=['0-2m', '3-5m', '6-11m', '1-2y', '3-6y', '7y+']).astype(str)
size = t.MaturitySize.map({1: 'small', 2: 'medium', 3: 'large', 4: 'xl'})
F = pd.DataFrame({
    'age': kind + ' ' + band,
    'sex': t.Gender.map({1: 'male', 2: 'female', 3: 'mixed'}),
    'size': size,
    'fur': t.FurLength.map({1: 'short', 2: 'medium', 3: 'long'}),
    'ster': np.where(t.Sterilized == 1, 'yes', 'no or unsure'),
    'health': t.Health.map({1: 'healthy', 2: 'minor', 3: 'serious'}),
    'breed': np.where(t.Breed1.isin([264, 265, 266, 307]), 'mixed or local', 'named breed')})
H = pd.get_dummies(F, prefix_sep='|').astype(float)
# %% [markdown]
# ## 3. Forecasts for rescuers the model has never seen
# Five folds, split by rescuer. We compare a simple points table with boosted trees and with one average for every pet.
# %%
flat, points, trees = np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t))
for tr, te in GroupKFold(5).split(H, y, groups):
    flat[te] = y[tr].mean()
    points[te] = Ridge(alpha=5).fit(H.iloc[tr], y[tr]).predict(H.iloc[te]).clip(3, 100)
    trees[te] = HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, random_state=0).fit(H.iloc[tr], y[tr]).predict(H.iloc[te]).clip(3, 100)
for name, p in [('one average', flat), ('points table', points), ('boosted trees', trees)]:
    print(f'{name:14} average miss {np.abs(p - y).mean():.1f} days, explains {1 - ((p - y)**2).sum() / ((y - y.mean())**2).sum():.1%} of the spread')
# %% [markdown]
# One pet is hard to forecast. A fund does not need that: it needs the **average of a group** to be right. So we sort pets into five groups by forecast and compare with what really happened.
# %%
edges = [0, 35, 42, 49, 57, 101]; k = np.digitize(points, edges) - 1
cal = pd.DataFrame([{'pets': (k == i).sum(), 'forecast days': points[k == i].mean(), 'real days': y[k == i].mean()} for i in range(5)]).round(1)
print(cal.to_string(index=False))
fig, ax = plt.subplots(figsize=(5, 4)); ax.plot([25, 70], [25, 70], '--', color='#888'); ax.plot(cal['forecast days'], cal['real days'], 'o-', color='#0d5c52')
ax.set(xlabel='forecast days', ylabel='real days', title='Groups of pets: forecast and reality'); plt.show()
# %% [markdown]
# ## 4. Does the money last?
# Price = forecast days x food cost per day x safety margin.
#
# Food cost per day uses grams from Hill's adult feeding charts and Malaysian shop prices (SmartHeart 9 kg at RM 90.40, Friskies 6 kg at RM 83.00), rounded up. The weight for each dog size is our assumption, and young animals are priced as adults.
#
# We draw 200 past listings, charge each its price, pay for food until each pet's real adoption, and see if money is left. We repeat this 5,000 times for three kinds of supporter choice. "One price" charges every pet of the same food cost for the same average number of days.
# %%
FOOD = {'small': 1.7, 'medium': 2.7, 'large': 3.7, 'xl': 4.5}
food = np.where(kind == 'cat', .9, size.map(FOOD)).astype(float)
rng = np.random.default_rng(11); everyone = np.arange(len(t))
adult = ((t.Age >= 12) & (F.breed == 'mixed or local')).values; baby = (t.Age <= 2).values
def draw(mix):
    if mix == 'any pets': return rng.choice(everyone, 200, replace=False)
    m = adult if mix == 'mostly adult local breeds' else baby
    return np.r_[rng.choice(everyone[m], 160, replace=False), rng.choice(everyone[~m], 40, replace=False)]
MIXES = ['any pets', 'mostly adult local breeds', 'mostly puppies and kittens']
draws = {m: [draw(m) for _ in range(5000)] for m in MIXES}
code = pd.factorize(t.RescuerID)[0]; order = np.argsort(code, kind='stable'); by = np.split(order, np.cumsum(np.bincount(code))[:-1])
def rescuers():
    out = []
    for u in rng.permutation(len(by)):
        out.extend(rng.permutation(by[u])[:10])
        if len(out) >= 200: return np.array(out)
draws['whole rescuers, up to 10 pets each'] = [rescuers() for _ in range(5000)]
def ruin(pred, margin, real=y, cost=food):
    return {m: np.mean([margin * (pred[i] * cost[i]).sum() < (real[i] * cost[i]).sum() for i in d]) for m, d in draws.items()}
res = pd.DataFrame({'one +20%': ruin(flat, 1.2), 'ours +15%': ruin(points, 1.15), 'ours +20%': ruin(points, 1.2), 'ours +25%': ruin(points, 1.25), 'ours +30%': ruin(points, 1.3)})
print('Share of 5,000 funds that run out (%), counted in RM. +20% means a 20% safety margin.'); print((res * 100).round(1).to_string())
# %%
res = res[['one +20%', 'ours +20%', 'ours +25%']]
ax = (res * 100).plot.barh(figsize=(8, 4), color=['#b3372f', '#0d5c52', '#7fb3a8']); ax.invert_yaxis(); ax.set(xlabel='% of funds that run out', title='Our prices keep the fund alive when supporters pick long waiters'); plt.tight_layout(); plt.show()
# %% [markdown]
# ## 5. What if the middle of each range is wrong?
# Prices stay the same. Real waits are moved to an early or late point inside each range.
# %%
rows = {}
for name, days in [('early', {0: 0, 1: 1, 2: 8, 3: 31, 4: 100}), ('middle', MID), ('late', {0: 0, 1: 7, 2: 30, 3: 90, 4: 100})]:
    real = t.AdoptionSpeed.map(days).astype(float).values
    for mg in (1.2, 1.3, 1.4): rows[f'{name} +{round(mg * 100 - 100)}%'] = ruin(points, mg, real)
print('Share of funds that run out (%)'); print((pd.DataFrame(rows).T * 100).round(1).rename(columns={'mostly adult local breeds': 'adult local', 'mostly puppies and kittens': 'babies', 'whole rescuers, up to 10 pets each': 'whole rescuers'}).to_string())
# %% [markdown]
# "Late" is the harshest case: every adopted pet stays until the last day of its range. There a 20% margin is not enough and most funds run out. The data cannot tell us the exact days, so a pilot should record them, start with a larger reserve, and reset the margin from what it sees.
# %% [markdown]
# ## 6. The points table used by the website
# The site runs this table in the browser, so a price costs nothing to compute.
# %%
m = Ridge(alpha=5).fit(H, y); w = pd.Series(m.coef_, H.columns); base = m.intercept_
for f in F:
    c = [x for x in H if x.startswith(f + '|')]; mu = (H[c].mean() * w[c]).sum(); w[c] -= mu; base += mu
table = {'base': round(float(base), 1), **{f: {x.split('|')[1]: round(float(w[x]), 1) for x in H if x.startswith(f + '|')} for f in F}}
print(json.dumps(table, indent=1)); json.dump(table, open('price_table.json', 'w'))
print('DONE')
# %% [markdown]
# ## Limits
# - One forecast can be far off for one pet. The method works for a pool of pets.
# - The listings are old, and give waiting time in ranges.
# - These are past listings. Full food cover could itself change how long pets wait, and only a real pilot can show that.
# - We raised the margin after seeing the test with whole rescuers, so the margin is a choice informed by this data. A pilot should check it again.
