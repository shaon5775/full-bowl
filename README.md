# Full Bowl

Pay once, and a rescue pet eats until it finds a home. Built for the PetFinder.my AI Fur Good hackathon on Kaggle.

Supporters fill one pet's food bowl together. Once the bowl is full, the pet is fed until it is adopted, for up to 100 days. Money left over from quick adoptions feeds pets that wait longer. A forecast sets each pet's price, so the fund lasts even when supporters choose the pets that wait longest.

**Live demo:** https://full-bowl.pages.dev

**This is a demo.** Every pet and rescuer is invented, and no real money moves.

## Run it

The site has no libraries and no build step.

```
cd site
python -m http.server 8000
```

Then open http://localhost:8000.

## What is here

| Path | What it is |
|---|---|
| `site/model.js` | The price table and the forecast, which runs in the browser |
| `site/app.js`, `index.html`, `style.css` | The pages |
| `notebook/full-bowl.ipynb` | Training, validation and money tests (runs on Kaggle with the competition data attached) |
| `notebook/full_bowl.py`, `build.py` | The notebook's source and the script that builds it |
| `FOOD-COST-SOURCES.md` | Where the food costs come from |

## Main result

Share of 5,000 test funds that ran out of money, with 20% added for safety:

| Supporters pick | One price | Our prices |
|---|---|---|
| Any pets | 0.5% | 0.1% |
| Mostly adult local breeds | 100% | 0.7% |
| Mostly puppies and kittens | 0% | 0.1% |
| Rescuers bring up to 10 pets each | 9.7% | 1.8% |

The data gives waiting time only in ranges, and these tests use the middle of each range. If every pet waited until the last day of its range, a 20% margin would usually not be enough. The notebook shows this test too.

## Data and licence

Data credit: PetFinder.my. No competition data is included here. The code is under the MIT licence.
