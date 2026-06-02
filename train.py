import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle

print("1. Loading dataset...")
df = pd.read_csv('featured_student_health_data.csv')
target = 'Health_Risk_Level'

# Drop ID as it holds no predictive value
X = df.drop(columns=['Student_ID', target])
y = df[target]

print("2. Encoding categorical variables...")
X = pd.get_dummies(X, drop_first=True)

print("3. Splitting into Training and Testing sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("4. Training Random Forest Model...")
rf_model = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10)
rf_model.fit(X_train, y_train)

# Evaluate the model
y_pred = rf_model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

print("5. Saving Model and Feature architecture...")
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
with open('rf_features.pkl', 'wb') as f:
    pickle.dump(list(X_train.columns), f)

print("✅ Training complete! Ready for backend integration.")