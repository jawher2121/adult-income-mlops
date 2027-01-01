# Adult Income · Classification and model serving

**How much does 82% accuracy tell us?** On a held-out split of the UCI Adult dataset, logistic regression beats the majority-class baseline by 6.1 percentage points. It still misses 888 of the 1,568 records above the income threshold. That gap is why I track recall alongside overall accuracy.

| Test result | Value |
| --- | ---: |
| Records held out | 6,513 |
| Majority-class accuracy | 75.9% |
| Model accuracy | 82.0% |
| Precision for income over $50K | 70.7% |
| Recall for income over $50K | 43.4% |
| F1 for income over $50K | 0.538 |

## Reproduce the run

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python download.py
python main.py all
python -m pytest -q
```

[download.py](download.py) checks the SHA-256 digest of the original `adult.data` file. The full run trains the pipeline, saves it in `models/`, checks that predictions survive a reload, and records the model and evaluation in MLflow. To skip tracking, run `python main.py train` followed by `python main.py evaluate`.

## Try the API

Run `python -m uvicorn app:app` and open [Swagger UI](http://127.0.0.1:8000/docs). Expand **POST /predict**, select **Try it out**, and execute the example. The response contains the predicted class, income bracket and probability of income above $50K. Invalid inputs return HTTP 422. A missing model returns HTTP 503.

Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` from the same directory to inspect **Adult Income** in the [local experiment tracker](http://127.0.0.1:5000). Load only models you trained or trust.

## Evaluation design

- Split the 32,561 rows in the training file into stratified training and test sets with seed 42. The separately published UCI test file is unused.
- Fit median imputation and scaling on five numerical features. Impute and one-hot encode work class and occupation. All preprocessing is fitted on the 26,048 training records.
- Compare the default decision threshold with always predicting the lower bracket. The test confusion matrix has 4,663 true negatives, 282 false positives, 888 false negatives and 680 true positives.

This is a historical classification exercise. The data reflect social and economic disparities. These estimates should never drive decisions about individuals.

**Data credit** · Barry Becker and Ronny Kohavi, [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository (1996), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
