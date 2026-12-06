# 🎓 Personalised Learning Analytics: Can We Predict Student Dropout?

> A big-data learning-analytics project built with **Apache PySpark** to predict student dropout and segment
> learners, then re-analysed reproducibly. The re-analysis rebuilds the models with a correct pipeline and shows,
> live, how a common data-leakage mistake can turn a coin-toss model into an apparently excellent one.

### 🔴 [Open the live interactive app](ADD-YOUR-STREAMLIT-LINK-HERE)

![Apache Spark](https://img.shields.io/badge/Apache_PySpark-E25A1C?style=flat&logo=apachespark&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-B0136B?style=flat)
![Tableau](https://img.shields.io/badge/Tableau-1F4E79?style=flat&logo=tableau&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

---

## 🎯 Research Question

Can online-learning behaviour (video time, quiz activity, forum participation, assignment completion, engagement
level and learning style) be used to predict which students are likely to drop out, and does a careful,
leakage-free evaluation support the original high accuracy?

---

## ⚡ Original Big-Data Pipeline (Apache PySpark)

| Stage | What was done |
|---|---|
| **Environment** | Installed and configured Java, Hadoop and the Spark shell; ran **Apache PySpark** in Jupyter |
| **Data processing** | Loaded 10,000 student records into Spark DataFrames; handled missing values, encoded categorical features and scaled numeric features |
| **Class imbalance** | Applied SMOTE to balance dropout vs non-dropout students |
| **Classification** | Trained Gradient Boosting, Random Forest, Decision Tree and Logistic Regression with **Spark MLlib**, and KNN with scikit-learn (80/20 split, seed 42) |
| **Clustering** | K-Means with PCA to segment learners; quality measured with the silhouette score |
| **Visualisation** | Explored engagement, performance and dropout patterns in **Tableau** dashboards |

The interactive app reproduces the same steps with scikit-learn and imbalanced-learn, so the analysis runs in a
browser without a Spark cluster.

---

## 🔍 Key Findings from the Re-analysis

| | Finding |
|---|---|
| 🧪 **The original 87% came from data leakage** | SMOTE was applied before the train/test split, so test students had synthetic copies in training. Repeating that order reproduces the reported results almost exactly (accuracy **86.4%**, AUC **0.87**) |
| ✅ **Done correctly, no model predicts dropout** | With SMOTE applied to training data only, every model scores **AUC ≈ 0.5**, the level of a coin toss |
| 🎲 **The label-shuffle test confirms it** | With dropout labels randomly shuffled, the leaky pipeline still scores **AUC 0.87**, so the score measures leakage, not learning |
| 🔍 **The leaky model learned to spot synthetic rows** | Gradient Boosting flags **98%** of SMOTE-generated rows but **0%** of real dropouts |
| 📊 **The dataset has no real relationships** | The largest correlation between any two features is **0.03**, and dropout is about **20%** in every engagement level, course and learning style (chi-square, all p > 0.28), which suggests the data was randomly generated |
| 🧩 **No natural learner groups** | K-Means silhouette is about **0.1** on the real features; higher values appear only after squashing the data to 2-D with PCA |

---

## 🖥️ Interactive App

The app reads like an investigation report: choose a chapter from the sidebar, or use the buttons at the bottom
of each page to move to the next one.

| Chapter | What you can do |
|---|---|
| 📌 **Overview** | Research question, the PySpark pipeline, key findings, leaky vs correct AUC for every model |
| 🔎 **Data explorer** | Distributions, comparisons across groups, chi-square tests, correlation heatmap |
| 🤖 **Model lab** | Five models with a correct pipeline: metrics, ROC curves, confusion matrices, baseline comparison |
| 🧪 **Leakage lab** | Live demo of SMOTE-before-split leakage, with a label-shuffle toggle |
| 🧩 **Clustering** | K-Means with PCA, silhouette scores for k = 2 to 6, cluster profiles |
| 📋 **Reported vs reproduced** | Original Table 2 next to the leaky reproduction and the correct pipeline |
| 📚 **Lessons and methods** | Six practical rules for trustworthy education analytics |

🔗 The same dataset is also run through a separate early-warning pipeline, next to real university records, in my
[Student Outcomes Prediction](https://github.com/anujag14/student_outcomes_prediction) project. There it scores
AUC of about 0.50, against 0.91 on the real data.

---

## 📚 Lessons

1. **Split first, then resample.** Fit SMOTE, scaling and encoding on training data only (an `imblearn` pipeline
   does this automatically).
2. **Test on real people only.** Synthetic rows must never appear in a test set.
3. **Always report a baseline.** With 80% non-dropouts, 80% accuracy is free.
4. **Use the label-shuffle test.** If a model still scores well on random labels, the evaluation is broken.
5. **Look at the data before modelling.** A completely flat correlation heatmap is a warning sign.
6. **Check that numbers agree.** Confusion matrices, precision and recall must be consistent with each other.

---

## 🗂️ Repository Structure

```
Personalised_learning_analysis/
├── app.py                              # Streamlit app
├── requirements.txt
├── .streamlit/config.toml              # app theme
├── personalized_learning_dataset.csv   # 10,000 students, 15 columns
├── Personalised_learning_analysis.pdf  # original PySpark + Tableau report
└── README.md
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/anujag14/Personalised_learning_analysis.git
cd Personalised_learning_analysis
pip install -r requirements.txt
streamlit run app.py
```

The original PySpark workflow additionally needs Java, Hadoop and Spark installed, as described in the report.

---

## 👩‍💻 Author

**Anuja Gaikwad**, MSc Data Science (Distinction), Coventry University
📧 anujag1430@gmail.com &nbsp;|&nbsp; 🔗 [LinkedIn](https://www.linkedin.com/in/anujagaikwad) &nbsp;|&nbsp; 🐙 [GitHub](https://github.com/anujag14)

## 📄 License

MIT License. Free to use and adapt with attribution.


