# ============================================
# مشروع Churn - نسخة معالجة القيم المفقودة
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🚀 CHURN PREDICTION PROJECT - FULL PIPELINE")
print("="*60)

# ============================================
# تحميل البيانات (train)
# ============================================
print("\n📂 Loading training data...")

train_path = r'C:\Users\May\Downloads\train (2).csv'
df = pd.read_csv(train_path)

print(f"✅ Training data loaded successfully!")
print(f"📊 Original data shape: {df.shape}")

# حذف CustomerID
if 'CustomerID' in df.columns:
    df = df.drop(columns=['CustomerID'])
    print("🗑️ Dropped CustomerID column")

# ============================================
# معالجة القيم المفقودة
# ============================================
print("\n🔧 Handling missing values...")

print(f"Missing values before cleaning:\n{df.isnull().sum()}")

# حذف الصفوف اللي فيها NaN في عمود Churn (الهدف)
df = df.dropna(subset=['Churn'])
print(f"✅ Dropped rows with NaN in Churn column")

print(f"📊 Data shape after cleaning: {df.shape}")

# ============================================
# EDA سريع
# ============================================
print("\n📈 Exploratory Data Analysis...")

print(f"\nTarget distribution:\n{df['Churn'].value_counts()}")
print(f"Churn rate: {df['Churn'].mean()*100:.2f}%")

# رسم توزيع الهدف
plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df, palette=['green', 'red'])
plt.title('Churn Distribution (0=Stay, 1=Leave)')
plt.savefig('churn_distribution.png')
plt.show()

# ============================================
# تحديد الأعمدة
# ============================================
target = 'Churn'
numeric_features = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 
                    'Payment Delay', 'Total Spend', 'Last Interaction']
categorical_features = ['Gender', 'Subscription Type', 'Contract Length']

available_numeric = [col for col in numeric_features if col in df.columns]
available_categorical = [col for col in categorical_features if col in df.columns]

X = df[available_numeric + available_categorical]
y = df[target]

print(f"\n📊 Features shape: {X.shape}")
print(f"🎯 Target shape: {y.shape}")

# ============================================
# Preprocessing Pipeline
# ============================================
print("\n🔧 Building preprocessing pipeline...")

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, available_numeric),
        ('cat', categorical_transformer, available_categorical)
    ])

# ============================================
# تقسيم البيانات
# ============================================
print("\n✂️ Splitting data...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")

# ============================================
# تدريب 4 نماذج
# ============================================
print("\n🤖 Training models...")
print("="*60)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False),
    'Decision Tree': DecisionTreeClassifier(random_state=42)
}

results = []
best_model = None
best_f1 = 0

for name, model in models.items():
    print(f"\n📊 Training {name}...")
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_val)
    y_proba = pipeline.predict_proba(X_val)[:, 1]
    
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, zero_division=0)
    rec = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    auc = roc_auc_score(y_val, y_proba)
    
    results.append({
        'Model': name,
        'Accuracy': f'{acc:.4f}',
        'Precision': f'{prec:.4f}',
        'Recall': f'{rec:.4f}',
        'F1-Score': f'{f1:.4f}',
        'ROC-AUC': f'{auc:.4f}'
    })
    
    print(f"  ✅ Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = name

results_df = pd.DataFrame(results)
print("\n" + "="*60)
print("📊 MODELS COMPARISON")
print("="*60)
print(results_df.to_string(index=False))
print(f"\n🏆 Best model: {best_model_name} (F1-Score: {best_f1:.4f})")

# ============================================
# تحسين أفضل نموذج
# ============================================
print("\n🔧 Hyperparameter Tuning...")
print("="*60)

if best_model_name == 'Random Forest':
    base_model = RandomForestClassifier(random_state=42)
    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5]
    }
elif best_model_name == 'XGBoost':
    base_model = XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False)
    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 6, 9],
        'classifier__learning_rate': [0.01, 0.1, 0.3]
    }
elif best_model_name == 'Decision Tree':
    base_model = DecisionTreeClassifier(random_state=42)
    param_grid = {
        'classifier__max_depth': [None, 5, 10, 15],
        'classifier__min_samples_split': [2, 5, 10]
    }
else:
    base_model = LogisticRegression(random_state=42, max_iter=1000)
    param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10],
        'classifier__penalty': ['l1', 'l2'],
        'classifier__solver': ['liblinear', 'saga']
    }

tuned_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', base_model)])

grid_search = GridSearchCV(
    tuned_pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
grid_search.fit(X_train, y_train)

print(f"✅ Best parameters: {grid_search.best_params_}")
print(f"✅ Best CV F1-Score: {grid_search.best_score_:.4f}")

# تقييم النموذج المحسن
best_tuned_model = grid_search.best_estimator_
y_pred_tuned = best_tuned_model.predict(X_val)
y_proba_tuned = best_tuned_model.predict_proba(X_val)[:, 1]

print("\n" + "="*60)
print("🎯 FINAL MODEL PERFORMANCE (After Tuning)")
print("="*60)
final_acc = accuracy_score(y_val, y_pred_tuned)
final_prec = precision_score(y_val, y_pred_tuned, zero_division=0)
final_rec = recall_score(y_val, y_pred_tuned, zero_division=0)
final_f1 = f1_score(y_val, y_pred_tuned, zero_division=0)
final_auc = roc_auc_score(y_val, y_proba_tuned)

print(f"Accuracy:  {final_acc:.4f}")
print(f"Precision: {final_prec:.4f}")
print(f"Recall:    {final_rec:.4f}")
print(f"F1-Score:  {final_f1:.4f}")
print(f"ROC-AUC:   {final_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_val, y_pred_tuned)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Stay', 'Churn'], yticklabels=['Stay', 'Churn'])
plt.title(f'Confusion Matrix - {best_model_name} (Tuned)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.show()

print("\n📊 Classification Report:")
print(classification_report(y_val, y_pred_tuned, target_names=['Stay', 'Churn']))

# ============================================
# حفظ النموذج
# ============================================
joblib.dump(best_tuned_model, 'best_churn_model.pkl')
print("\n💾 Model saved as 'best_churn_model.pkl'")

# ============================================
# التنبؤ على بيانات الاختبار - باستخدام الباث بتاعك
# ============================================
print("\n" + "="*60)
print("📊 PREDICTING ON TEST DATA")
print("="*60)

try:
    # تم تعديل المسار هنا إلى ملف test.csv الخاص بك
    test_path = r'C:\Users\May\Downloads\test.csv'
    test_df = pd.read_csv(test_path)
    print(f"✅ Test data loaded from: {test_path}")
    print(f"📊 Test data shape: {test_df.shape}")
    
    # حفظ CustomerID لو موجود
    if 'CustomerID' in test_df.columns:
        test_ids = test_df['CustomerID']
        test_df = test_df.drop(columns=['CustomerID'])
        print("🗑️ Dropped CustomerID column from test data")
    else:
        test_ids = None
        print("⚠️ No CustomerID column found in test data")
    
    # التأكد من وجود كل الأعمدة المطلوبة
    for col in available_numeric + available_categorical:
        if col not in test_df.columns:
            test_df[col] = 0
            print(f"⚠️ Added missing column: {col}")
    
    # التنبؤ
    test_predictions = best_tuned_model.predict(test_df)
    test_probabilities = best_tuned_model.predict_proba(test_df)[:, 1]
    
    # حفظ النتائج
    if test_ids is not None:
        results_test = pd.DataFrame({
            'CustomerID': test_ids,
            'Churn_Predicted': test_predictions,
            'Churn_Probability': test_probabilities
        })
    else:
        results_test = pd.DataFrame({
            'Churn_Predicted': test_predictions,
            'Churn_Probability': test_probabilities
        })
    
    results_test.to_csv('test_predictions.csv', index=False)
    print("\n✅ Predictions saved to 'test_predictions.csv'")
    print("\n📋 First 10 predictions:")
    print(results_test.head(10))
    
    print(f"\n📊 Prediction distribution:")
    dist = results_test['Churn_Predicted'].value_counts(normalize=True)
    if 1 in dist:
        print(f"   Will Churn (1): {dist[1]*100:.2f}%")
    if 0 in dist:
        print(f"   Will Stay  (0): {dist[0]*100:.2f}%")
    
    # رسم بياني للتوزيع
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    results_test['Churn_Predicted'].value_counts().plot(kind='bar', color=['green', 'red'])
    plt.title('Predicted Churn Distribution on Test Data')
    plt.xlabel('Churn (0=Stay, 1=Leave)')
    plt.ylabel('Count')
    
    plt.subplot(1,2,2)
    plt.hist(test_probabilities, bins=20, color='skyblue', edgecolor='black')
    plt.title('Churn Probability Distribution on Test Data')
    plt.xlabel('Probability of Churn')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('test_predictions_distribution.png')
    plt.show()
    
except FileNotFoundError:
    print(f"❌ Test file not found at: {test_path}")
    print("Please make sure the file exists or update the path")
except Exception as e:
    print(f"⚠️ Could not process test data: {e}")

# ============================================
# دالة للتنبؤ
# ============================================
print("\n" + "="*60)
print("🔮 PREDICTION FUNCTION READY")
print("="*60)

def predict_churn(Age, Gender, Tenure, Usage_Frequency, Support_Calls, 
                  Payment_Delay, Subscription_Type, Contract_Length, 
                  Total_Spend, Last_Interaction):
    
    input_data = pd.DataFrame([{
        'Age': Age,
        'Gender': Gender,
        'Tenure': Tenure,
        'Usage Frequency': Usage_Frequency,
        'Support Calls': Support_Calls,
        'Payment Delay': Payment_Delay,
        'Subscription Type': Subscription_Type,
        'Contract Length': Contract_Length,
        'Total Spend': Total_Spend,
        'Last Interaction': Last_Interaction
    }])
    
    prediction = best_tuned_model.predict(input_data)[0]
    probability = best_tuned_model.predict_proba(input_data)[0, 1]
    
    result = "⚠️ WILL CHURN" if prediction == 1 else "✅ WILL STAY"
    print(f"\n🔮 Prediction: {result}")
    print(f"📊 Churn Probability: {probability:.2%}")
    
    return prediction, probability

print("\n✅ Project completed successfully!")
print("\n📁 Output files generated:")
print("   🎯 best_churn_model.pkl - Trained model")
print("   📊 test_predictions.csv - Predictions on test data")
print("   📈 churn_distribution.png - Training target distribution")
print("   🔥 confusion_matrix.png - Model performance")
print("   📉 test_predictions_distribution.png - Test predictions plot")