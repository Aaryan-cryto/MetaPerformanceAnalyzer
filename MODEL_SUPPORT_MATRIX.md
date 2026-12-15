# MODEL_SUPPORT_MATRIX.md

A framework is listed as **supported** only when its adapter is implemented **and** its tests pass. The `/api/v1/models/frameworks` endpoint reports the same status at runtime.

| Framework | Status | Train | Epoch training | Evaluate | Benchmark | Safe load format | Devices | Evidence |
|---|---|---|---|---|---|---|---|---|
| scikit-learn | **Supported** | ✅ | ✅ (iterative estimators) | ✅ | ✅ | `.skops` (allow-listed types); `.pkl`/`.joblib` only with explicit trust, local mode only | CPU | `tests/test_adapters.py` (every catalogue model trains and predicts), `tests/test_api.py` |
| XGBoost | **Supported** (`XGBClassifier`, `XGBRegressor`) | ✅ | — | ✅ | ✅ | `.skops` (allow-listed types) | CPU | `tests/test_hardening.py::test_boosting_frameworks_end_to_end` |
| LightGBM | **Supported** (`LGBMClassifier`, `LGBMRegressor`) | ✅ | — | ✅ | ✅ | `.skops` (allow-listed types) | CPU | same test |
| PyTorch | **Supported** (tabular MLPs) | ✅ | ✅ (always epoch-based) | ✅ | ✅ | `.zip` of allow-listed skops preprocessing + tensor-only weights (`torch.load(weights_only=True)`) + JSON | CPU, **Apple GPU (MPS)**, CUDA (untested) | `tests/test_torch_adapter.py` (15 tests, real training on CPU and MPS), `tests/test_api.py::test_pytorch_train_on_accelerator_then_evaluate` |
| TensorFlow / Keras, Hugging Face Transformers, custom Python models | Not supported | — | — | — | — | — | — | — |

## scikit-learn catalogue (26 estimators)

All entries were trained and used for prediction by `test_every_catalogue_model_trains_and_predicts`. The one exception is `AgglomerativeClustering`, which is transductive; it is exercised by the API clustering test.

| Task | Estimators | Epoch training (`partial_fit`) |
|---|---|---|
| Classification | LogisticRegression*, SVC*, RandomForestClassifier*, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, DecisionTreeClassifier, KNeighborsClassifier, GaussianNB, SGDClassifier, MLPClassifier | SGDClassifier, MLPClassifier |
| Regression | LinearRegression*, Ridge, Lasso, DecisionTreeRegressor*, RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, KNeighborsRegressor, SVR, SGDRegressor, MLPRegressor | SGDRegressor, MLPRegressor |
| Clustering | KMeans*, MiniBatchKMeans, GaussianMixture, AgglomerativeClustering (transductive: evaluated on the rows it was fitted on) | MiniBatchKMeans |

\* = present in the original project.

## PyTorch catalogue

| Model | Task | Parameters (defaults) |
|---|---|---|
| TorchMLPClassifier | classification | `hidden_layers=[128, 64]`, `dropout=0.1`, `activation=relu` (relu/gelu/tanh), `optimizer=adam` (adam/adamw/sgd), `lr=1e-3`, `weight_decay=0` |
| TorchMLPRegressor | regression | same; trained on a standardised target |

PyTorch models downloaded from the app (`.zip`) can be uploaded again, here or on another installation. Custom architectures and CNN/transformer models are not supported.

## Metrics by task

| Task | Metrics |
|---|---|
| Classification | accuracy, balanced_accuracy, precision/recall/F1 (macro, weighted, micro), MCC, specificity, ROC-AUC, PR-AUC, log-loss, confusion matrix, per-class report. ROC-AUC, PR-AUC and log-loss need `predict_proba`; otherwise they are marked unavailable. |
| Regression | MAE, MSE, RMSE, R², MAPE (unavailable when `y_true` contains 0), median AE, max error |
| Clustering | silhouette (seeded 5000-row sample above 5000 rows), Davies-Bouldin, Calinski-Harabasz; plus ARI and NMI when ground-truth labels are supplied |
| NLP / generative / CV / time-series | Not supported |
