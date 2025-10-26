import matplotlib.pyplot as plt
import joblib

# Load trained model
model = joblib.load('saved_models/credit_card_model.pkl')

# Feature names from your ML file
features = [
    'age', 'monthly_salary', 'shopping_spend', 'dining_spend',
    'travel_spend', 'fuel_spend', 'lifestyle_encoded', 'card_usage_encoded'
]

# Get feature importance
importances = model.feature_importances_

# --- 1️⃣ FEATURE IMPORTANCE ---
plt.figure(figsize=(8,5))
plt.barh(features, importances, color='skyblue', edgecolor='black')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.title('Feature Importance in Credit Card Recommendation Model')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300)
plt.show()

# --- 2️⃣ TRAINING VS TESTING ACCURACY ---
train_acc = 0.924  # replace with your actual accuracy
test_acc = 0.897

plt.figure(figsize=(5,5))
plt.bar(['Training', 'Testing'], [train_acc, test_acc],
        color=['steelblue', 'seagreen'], edgecolor='black')
plt.ylim(0, 1)
plt.title('Training vs Testing Accuracy')
plt.ylabel('Accuracy')
plt.text(0, train_acc + 0.02, f'{train_acc*100:.1f}%', ha='center')
plt.text(1, test_acc + 0.02, f'{test_acc*100:.1f}%', ha='center')
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300)
plt.show()
