# Analysis Report

> **Part 7 — Communicating Findings (10 points)**
>
> Replace every `TODO` below with your own writing. The autograder checks that
> every section is filled in (no `TODO` left) and that the text under each
> **Your answer:** line meets the minimum word count shown in the heading.
> Your instructor reads and grades the quality.
>
> Use the numbers your code produced: quote them. Writing "survival was higher for
> women" earns less credit than "74.2% of women survived compared to 18.9% of men".

**Student name:** Rihab Siraj

**GitHub username:** rihab6616

---

## 1. Sales Insights — Part 3 (min. 80 words)

Which countries and product categories drive revenue and profit? Which category
has the best profit *margin*, and why might that matter more than revenue?
Describe the shape of the `Revenue` distribution (mean vs median, skew) and
what it tells you about typical orders.

**Your answer:**

Bikes lead revenue (2,712,252) and profit (903,772), ahead of Accessories (649,492) and Clothing (381,327); US leads countries (1,204,130), then Australia (980,911) and UK (477,554). Margin matters because Accessories keep 58.75% vs Bikes' 33.32%. Revenue is right-skewed (3.39), so the median (218) fits a normal order better than the mean (748.61).

Bikes make the most money because each one costs way more (~2,295 vs ~5), so a few sales easily beat lots of cheap accessories. On $100 each, you'd keep $58.75 from accessories and $33.32 from bikes. If stock gets tight or ads get pricey, that cushion saves you. The biggest orders weren't huge quantities—just 3 or 4 bikes at around 3,578 each.

## 2. Data Cleaning Decisions — Part 4 (min. 80 words)

List the data-quality problems you found in `employees_messy.csv` and how you
fixed each one. Justify at least two choices, for example: why cap salary
outliers instead of deleting the rows? Why fill missing salaries with the
*department* median instead of the overall mean?

**Your answer:**

Dropped 6 duplicates (126 to 120), fixed 10 names, 10 cities, and 5 departments, cleared bad ages (-4, 230) and scores (-10, 145), capped salary typos (87k–120k to ~9,818), and filled gaps (9 salaries, 9 scores, 8 ages, 4 cities, 3 education). Capping keeps rows; department medians avoid distortion (Engineering 7,003 vs Sales 5,350).

Deleting those 3 people wipes out their real ages, roles, tenure, and work history too. Giving a sales person the overall average is unfair because higher-paid teams like engineering pull the average up, so sales gets judged or filled against pay scales they aren't even in.

## 3. Titanic EDA Findings — Part 5 (min. 100 words)

What were the strongest factors linked to survival? Refer to at least **two**
of the charts you created in `outputs/` and explain what each one shows.
Mention one relationship between variables from the correlation heatmap.

**Your answer:**

Sex and class mattered most: women (74.2% vs 18.89% men) and 1st class (62.96% vs 24.24% 3rd), with kids (57.97%) beating seniors (22.73%). plot_survival_by_class shows the class drop and plot_fare_by_class shows fare spread. Heatmap -0.55 means lower class numbers match higher fares.

Women and children probably survived more because of "women and children first" evacuation rules and crew priorities. 1st class had better odds from closer access to lifeboats, better info, and fewer barriers getting on deck. The fare chart shows 1st class tickets way higher and way more spread out (big outliers) than 3rd class.

## 4. Model Results — Part 6 (min. 100 words)

Paste your model comparison table (accuracy, precision, recall, F1) below and
answer:

- Which model performed best, and by which metric?
- In plain language, what do the false negatives in your confusion matrix represent?
- What did the tree-depth experiment show about overfitting?
- Why must the scaler be fitted on the training data only?

**Your answer:**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN | 0.8156 | 0.7903 | 0.7101 | 0.7481 |
| Logistic regression | 0.8045 | 0.7833 | 0.6812 | 0.7287 |
| Decision tree | 0.7877 | 0.8444 | 0.5507 | 0.6667 |

KNN won on F1 (0.7481) and accuracy (0.8156) over logistic regression (0.7287) and decision tree (0.6667). Its 20 false negatives are survivors predicted dead. Depth 16's jump (96.6% train vs 80.4% test) is overfitting. Fit the scaler on train only to prevent leakage.

Overfitting is cramming exact practice answers instead of learning the idea, so you freeze on a slightly different test. Leakage is peeking at the answer key or test info while training, like letting test stats shape the scaler. High precision (0.8444) + low recall (0.5507) on the tree means when it does call someone a survivor it's usually right, it's just way too picky and misses loads of real ones.

## 5. Reflection (min. 50 words)

What was the most challenging part of this assignment? Name one thing you
would do next to improve the analysis or the model, such as a new feature,
more data, or a different algorithm.

**Your answer:**

Honestly the hardest part was keeping track of all the little formatting and column rules across 6 parts so tests didn't randomly fail. Next thing I'd try is adding a new feature (like fare-per-person) or testing another model to see if recall improves. Fare per person stops a family of 5 sharing one ticket price from making each person look like they paid the full fare on their own.
