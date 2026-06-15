import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

# Import customizable feature extraction function
from feature_extraction import extract_features

# Define paths
WORKSPACE_DIR = '/Users/hamzavedatcengiz/Documents/anlambilim/proje'
RESULTS_DIR = os.path.join(WORKSPACE_DIR, 'results')
DATA_DIR = os.path.join(WORKSPACE_DIR, 'data')
DATA_PATH = os.path.join(DATA_DIR, 'balanced_multiclass.csv')

os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    print("\n" + "="*60)
    print("M O D E L   3 :   Ç O K L U   S I N I F L A N D I R M A")
    print("Hedef: Yeniden sorgulama sonrası 5 davranış sınıfını tahmin etme")
    print("="*60)
    
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Veri seti bulunamadı: {DATA_PATH}. Önce data_preparation.py çalıştırılmalıdır.")
        
    df_raw = pd.read_csv(DATA_PATH)
    
    # Extract features dynamically
    df = extract_features(df_raw)
    
    features = [col for col in df.columns if col not in ['dataset_index', 'first_answer_correct', 'transition_class', 'answer_changed']]
    print(f"Kullanılan Özellikler ({len(features)}): {features}")
    
    X = df[features].values
    y = df['transition_class'].values
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    skf = StratifiedKFold(n_splits=11, shuffle=True, random_state=42)
    
    train_accs, test_accs = [], []
    all_y_test, all_y_pred = [], []
    feature_importances_list = []
    
    print(f"\nStratified 11-Fold Cross-Validation Başlıyor...")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y_encoded)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
        
        # Train XGBoost Classifier with stronger regularization to prevent overfitting
        model = XGBClassifier(
            n_estimators=100, 
            max_depth=4, 
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            min_child_weight=1,
            gamma=3.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42, 
            eval_metric='mlogloss'
        )
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
        model.fit(X_train, y_train, sample_weight=sample_weights)
        
        # Predict
        y_train_pred = model.predict(X_train)
        y_pred = model.predict(X_test)
        
        train_accs.append(accuracy_score(y_train, y_train_pred))
        test_accs.append(accuracy_score(y_test, y_pred))
        
        all_y_test.extend(le.inverse_transform(y_test))
        all_y_pred.extend(le.inverse_transform(y_pred))
        feature_importances_list.append(model.feature_importances_)
        
    mean_train_acc = np.mean(train_accs)
    mean_test_acc = np.mean(test_accs)
    
    # Fit PCA for report and plotting
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # Loadings (components_ has shape (n_components, n_features))
    loadings = pca.components_
    
    pc1_loadings_str = ""
    pc1_loadings = loadings[0]
    sorted_pc1 = np.argsort(np.abs(pc1_loadings))[::-1]
    for i in range(5):
        idx = sorted_pc1[i]
        pc1_loadings_str += f"  - {features[idx]}: {pc1_loadings[idx]:.4f}\n"
        
    pc2_loadings_str = ""
    pc2_loadings = loadings[1]
    sorted_pc2 = np.argsort(np.abs(pc2_loadings))[::-1]
    for i in range(5):
        idx = sorted_pc2[i]
        pc2_loadings_str += f"  - {features[idx]}: {pc2_loadings[idx]:.4f}\n"
        
    classes_names = sorted(df['transition_class'].unique())
    
    # Cumulative Report
    cumulative_report = classification_report(all_y_test, all_y_pred, target_names=classes_names)
    
    detailed_report = f"""============================================================
MULTICLASS XGBOOST: 11-FOLD CROSS VALIDATION PERFORMANCE
============================================================
Mean Train Accuracy: {mean_train_acc:.4f} (± {np.std(train_accs):.4f})
Mean Test Accuracy : {mean_test_acc:.4f} (± {np.std(test_accs):.4f})

Cumulative Test Classification Report (All Folds):
{cumulative_report}
============================================================
PCA EXPLAINED VARIANCE & LOADINGS (COEFFICIENTS)
============================================================
PC1 Explained Variance: {pca.explained_variance_ratio_[0]*100:.2f}%
PC2 Explained Variance: {pca.explained_variance_ratio_[1]*100:.2f}%
 
Top Features contributing to PC1 
{pc1_loadings_str}
Top Features contributing to PC2
{pc2_loadings_str}"""
    
    print(f"\n{detailed_report}")
    
    # Save text report
    with open(os.path.join(RESULTS_DIR, 'multiclass_rf_report.txt'), 'w', encoding='utf-8') as f:
        f.write(detailed_report)
        
    # Plot Confusion Matrix
    plt.figure(figsize=(9, 8))
    cm = confusion_matrix(all_y_test, all_y_pred, labels=classes_names)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=classes_names,
                yticklabels=classes_names)
    plt.title('Multiclass XGBoost (11-Fold): Cumulative Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('Gerçek Sınıf', fontsize=12)
    plt.xlabel('Tahmin Edilen Sınıf', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'multiclass_confusion.png'), dpi=300)
    plt.close()
    
    # Plot Average Feature Importances
    plt.figure(figsize=(8, 6))
    avg_importances = np.mean(feature_importances_list, axis=0)
    indices = np.argsort(avg_importances)[::-1]
    sorted_features = [features[i] for i in indices]
    
    sns.barplot(x=avg_importances[indices], y=sorted_features, hue=sorted_features, legend=False, palette='plasma')
    plt.title('Multiclass XGBoost (11-Fold): Avg Feature Importances', fontsize=14, fontweight='bold')
    plt.xlabel('Ortalama Önem Derecesi (Gini Importance)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'multiclass_importance.png'), dpi=300)
    plt.close()
    
    # Plot PCA
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette='bright', alpha=0.7)
    plt.title('Multiclass XGBoost: PCA 2D Projection', fontsize=14, fontweight='bold')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
    plt.legend(title='Sınıf')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'multiclass_pca.png'), dpi=300)
    plt.close()


if __name__ == '__main__':
    main()
