import data_preparation
import train_binary
import train_multiclass
import train_change

def main():
    print("🚀 TÜM SÜREÇ BAŞLATILIYOR (Veri Hazırlığı + 3 Model Eğitimi) 🚀\n")
    
    # 1. Veri Hazırlama ve Dengeleme
    data_preparation.main()
    
    # 2. İkili Sınıflandırma (Doğruluk)
    train_binary.main()
    
    # 3. Değişim (Change) Tahmini (Model 2)
    train_change.main()
    
    # 4. Çoklu Sınıflandırma (Davranış) (Model 3)
    train_multiclass.main()
    
    print("\n🎉 TÜM MODÜLER ADIMLAR BAŞARIYLA TAMAMLANDI! 🎉")

if __name__ == '__main__':
    main()
