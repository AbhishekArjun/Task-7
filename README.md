🧠 Task 7: Support Vector Machines (SVM)
📌 Objective

The goal of this task is to implement Support Vector Machines (SVM) for linear and non-linear classification, visualize decision boundaries, and tune hyperparameters to improve model performance.

⚙️ Tools & Libraries

Python 3

NumPy → numerical operations

Matplotlib → visualization

Scikit-learn (sklearn) → datasets, preprocessing, SVM, model evaluation

📂 Dataset

We use the Breast Cancer Dataset available in sklearn.datasets.

Features: 30 numeric features

Target: Binary classification (0 = malignant, 1 = benign)

Shape: (569 samples, 30 features)

Additionally, a 2D synthetic dataset (make_classification) is generated for decision boundary visualization.

🛠️ Steps
1. Data Preparation

Load dataset (load_breast_cancer)

Split into train/test sets (70/30)

Standardize features using StandardScaler (important for SVM performance)

2. SVM with Linear Kernel

Trained with kernel="linear"

Evaluated using accuracy score and classification report

3. SVM with RBF Kernel

Trained with kernel="rbf", gamma='scale'

Captures non-linear decision boundaries

4. Decision Boundary Visualization

Created 2D synthetic dataset

Trained SVM with both Linear and RBF kernels

Plotted decision regions

5. Hyperparameter Tuning

Used GridSearchCV with parameters:

C = [0.1, 1, 10]

gamma = ['scale', 0.1, 1, 10]

kernel = ['rbf']

Selected best model based on cross-validation accuracy

📊 Results
Model	Accuracy (Test Set)
Linear SVM	~95%+
RBF Kernel SVM	~97%+
Best Tuned SVM	~98%+

(Exact results may vary slightly depending on random state)

📈 Visualizations

Linear Kernel SVM → clear linear separation

RBF Kernel SVM → smooth, curved boundaries handling complex cases

✅ Conclusion

SVM with RBF kernel performs better on the Breast Cancer dataset.

Hyperparameter tuning (C, gamma) further improves accuracy.

Visualizations confirm that RBF SVM captures non-linear boundaries effectively.

🚀 How to Run (Kaggle Notebook)

Open notebook on Kaggle.

Run all cells sequentially.

View accuracy scores, classification reports, and decision boundary plots.
