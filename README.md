# Customer Segmentation with K-Means

Segmenting 2,205 customers by demographics, spending and purchase behaviour so each group can be targeted differently. The notebook covers data cleaning, feature engineering, outlier handling, exploratory analysis, K-Means clustering on standardised features, and a PCA visualisation of the result.

![Customer segments in PCA space](images/customer_segmentation_pca.png)

## Results

K-Means with K = 4 produced four segments:

| Segment                        | Customers | Share | Profile                                                                                  | Suggested action                               |
| ------------------------------ | --------- | ----- | ---------------------------------------------------------------------------------------- | ---------------------------------------------- |
| High-value store shoppers      | 588       | 26.7% | Highest income (~75k) and spend (~1,274), mostly in-store, few web visits                | Loyalty and premium offers; in-store events    |
| Low-spend, recently active     | 559       | 25.4% | Lowest income (~33k) and spend (~105), purchased recently (recency ~25 days)             | Nurture with deals to grow basket size         |
| Low-spend, dormant             | 537       | 24.4% | Low income (~37k) and spend (~135), browse online, no recent purchase (recency ~75 days) | Low-cost win-back emails with a discount       |
| Engaged multi-channel shoppers | 521       | 23.6% | Mid-high income (~60k), spend ~878, most web purchases and strong store use              | Cross-sell and upsell; online-to-store bundles |

The suggested actions are hypotheses drawn from the segment profiles, not tested results.

## Key findings

- **Income drives spending.** `Income` and total spend have the strongest correlation (0.82), followed by income and store purchases (0.69).
- **Recency is independent.** It is essentially uncorrelated with income, age and spend, which is why it separates the two low-spend segments.
- **Education.** Average spend is similar for Graduation, Master and PhD (about 610 to 670), lower for 2n Cycle (about 500) and far lower for Basic (about 82, only 54 customers).
- **Age.** Average income rises with age, from about 46k (18-29) to about 66k (70+).
- **Campaign response.** Single, divorced and widowed customers accepted at least one campaign more often (30% to 34%) than married or together customers (about 25%).

## Method

1. **Cleaning:** dropped 24 rows with missing `Income`; checked for duplicates; parsed dates.
2. **Feature engineering:** `Age` (relative to the latest enrolment year, 2014), `Total_Spendings` (sum across six product categories), `total_children`, `AcceptedAny`.
3. **Outliers:** removed customers aged 90 or more and incomes above the IQR upper limit (about 118k). 11 rows removed in total, leaving 2,205.
4. **Modelling features:** Age, Income, Total_Spendings, NumWebPurchases, NumStorePurchases, NumWebVisitsMonth, Recency, standardised with `StandardScaler`.
5. **Choosing K:** compared WCSS (elbow) and silhouette score for K = 2 to 9.
6. **Visualisation:** PCA to two components (61.2% of variance), used for plotting only.

### Choosing K

| K     | WCSS      | Silhouette |
| ----- | --------- | ---------- |
| 2     | 9,693     | 0.332      |
| 3     | 8,480     | 0.264      |
| **4** | **7,643** | **0.194**  |
| 5     | 7,046     | 0.188      |
| 6     | 6,570     | 0.180      |
| 7     | 6,163     | 0.184      |
| 8     | 5,857     | 0.183      |
| 9     | 5,620     | 0.171      |

Silhouette is highest at K = 2 and K = 3, and the elbow curve has no sharp bend, so neither metric singles out K = 4. I chose K = 4 for interpretability: two or three segments are too coarse to target differently, and K = 4 is the best-scoring of the finer splits.

## Limitations

- **Weak cluster separation.** Silhouette is about 0.19, so the segments are overlapping groups rather than sharply distinct types. In the PCA plot, the two higher-spend segments overlap heavily.
- **K = 4 is a judgement call**, not the metric-optimal choice (see above).
- **Income and total spend are highly correlated (0.82)**, so income is partly double-counted in the clustering.
- **Small categories.** Some `Marital_Status` labels (`Alone`, `Absurd`, `YOLO`) have only 2 to 3 customers, so group-level results for them are unreliable. This column is not used in the model.
- **Cluster numbers are tied to `random_state=42`.** The notebook asserts the expected profile of each cluster before applying segment names, so it fails loudly if the numbering changes.

## Run it yourself

```bash
git clone https://github.com/visheshshera/customer-segmentation-project
cd customer-segmentation-project
pip install -r requirements.txt
jupyter notebook customer_segmentation.ipynb
```

Place the dataset CSV in the same folder as the notebook, named `customer_segmentation.csv` (see Data below).

## Data

The dataset has 2,240 customers and 29 columns covering demographics, product spend, purchase channels and campaign responses.

## Repository structure

```
.
├── customer_segmentation.ipynb
├── models
│   ├── features_ranges.pkl
│   ├── kmeans_model.pkl
│   └── scaler.pkl
├── images/
│   └── customer_segmentation_pca.png
├── app.py
├── customer_segmentation.csv
├── requirements.txt
├── segments.json
└── README.md
```

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib.
