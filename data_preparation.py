import os
import pandas as pd

# Define paths (relative so it works on Colab or anywhere)
WORKSPACE_DIR = os.getcwd()
DATA_DIR = os.path.join(WORKSPACE_DIR, 'data')
DATA_PATH = os.path.join(DATA_DIR, 'gsm8k_RECOVERY_DATA.csv')

os.makedirs(DATA_DIR, exist_ok=True)

# Selected raw columns to carry over for feature extraction later
# Dropped 'question' and 'first_answer' to drastically reduce CSV file size
RAW_COLUMNS = [
    'dataset_index', 
    'first_predicted_number', 'first_logprobs_json', 
    'first_answer_correct', 'transition_class', 'answer_changed'
]

def load_raw_data():
    if not os.path.exists(DATA_PATH):
        print(f"📥 Ham veri bulunamadı. Google Drive'dan {DATA_PATH} konumuna indiriliyor...")
        file_id = '1mNYW-yfagMNv4vdgyPRAK84gOJWFIVDA'
        try:
            import gdown
            gdown.download(id=file_id, output=DATA_PATH, quiet=False)
        except ImportError:
            raise ImportError("Veriyi otomatik indirmek için 'gdown' kütüphanesi gerekli. Lütfen '!pip install gdown' ile kurun.")
        
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError("Google Drive'dan indirme başarısız oldu!")
            
    print(f"🔄 {DATA_PATH} dosyasından ham veriler yükleniyor...")
    df = pd.read_csv(DATA_PATH)
    # Only keep the columns we need for feature extraction and targets
    df_clean = df[RAW_COLUMNS].dropna(subset=['first_logprobs_json']).reset_index(drop=True)
    print(f"Ham veri yüklendi: {len(df_clean)} geçerli satır.")
    return df_clean

def balance_binary(df, random_state=42):
    print("⚖️ Binary Sınıflandırma için ham veriyi dengeleme...")
    groups = {val: df[df['first_answer_correct'] == val] for val in df['first_answer_correct'].unique()}
    
    minority_size = min(len(g) for g in groups.values())
    selected = []
    for val, group in groups.items():
        selected.append(group.sample(n=minority_size, random_state=random_state))
        print(f" - Sınıf {val}: {minority_size} satır seçildi.")
        
    balanced = pd.concat(selected).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    out_path = os.path.join(DATA_DIR, 'balanced_binary.csv')
    balanced.to_csv(out_path, index=False)
    print(f"✅ Kaydedildi: {out_path} ({len(balanced)} satır)")
    return balanced

def balance_multiclass(df, target_total=1200, random_state=42):
    print("⚖️ Çoklu Sınıflandırma için ham veriyi dengeleme...")
    groups = {cls: df[df['transition_class'] == cls] for cls in df['transition_class'].unique()}
    
    minority_classes = ['wrong_wrong_changed', 'wrong_correct', 'correct_wrong']
    majority_classes = ['correct_correct', 'wrong_wrong_same']
    
    selected = []
    minority_count = 0
    
    for cls in minority_classes:
        if cls in groups:
            selected.append(groups[cls])
            minority_count += len(groups[cls])
            print(f" - Azınlık sınıfı '{cls}': {len(groups[cls])} satırın tamamı eklendi.")
            
    remaining = target_total - minority_count
    samples_per_majority = max(100, remaining // len(majority_classes))
    
    for cls in majority_classes:
        if cls in groups:
            n = min(len(groups[cls]), samples_per_majority)
            selected.append(groups[cls].sample(n=n, random_state=random_state))
            print(f" - Çoğunluk sınıfı '{cls}': {n} satır seçildi.")
            
    balanced = pd.concat(selected).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    out_path = os.path.join(DATA_DIR, 'balanced_multiclass.csv')
    balanced.to_csv(out_path, index=False)
    print(f"✅ Kaydedildi: {out_path} ({len(balanced)} satır)")
    return balanced

def balance_change(df, random_state=42):
    print("⚖️ Değişim Tahmini (Change) için ham veriyi dengeleme...")
    groups = {val: df[df['answer_changed'] == val] for val in df['answer_changed'].unique()}
    
    changed_samples = groups.get(1, pd.DataFrame())
    unchanged_samples = groups.get(0, pd.DataFrame())
    
    minority_size = len(changed_samples)
    selected = [changed_samples]
    print(f" - Azınlık sınıfı 1 (Değişti): {minority_size} satırın tamamı eklendi.")
    
    # For unchanged class, sample half incorrect, half correct
    unchanged_incorrect = unchanged_samples[unchanged_samples['first_answer_correct'] == 0]
    unchanged_correct = unchanged_samples[unchanged_samples['first_answer_correct'] == 1]
    
    n_incorrect = minority_size // 2
    n_correct = minority_size - n_incorrect
    
    print(f" - Sınıf 0 (Değişmedi) için: {n_incorrect} yanlış, {n_correct} doğru cevap seçiliyor...")
    
    unchanged_incorrect_sample = unchanged_incorrect.sample(n=n_incorrect, random_state=random_state)
    unchanged_correct_sample = unchanged_correct.sample(n=n_correct, random_state=random_state)
    
    selected.append(unchanged_incorrect_sample)
    selected.append(unchanged_correct_sample)
    
    balanced = pd.concat(selected).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    out_path = os.path.join(DATA_DIR, 'balanced_change.csv')
    balanced.to_csv(out_path, index=False)
    print(f"✅ Kaydedildi: {out_path} ({len(balanced)} satır)")
    return balanced

def main():
    df = load_raw_data()
    balance_binary(df)
    balance_multiclass(df)
    balance_change(df)
    print("🎉 Ham verilerin hazırlanması ve dengeleme tamamlandı!")

if __name__ == '__main__':
    main()
