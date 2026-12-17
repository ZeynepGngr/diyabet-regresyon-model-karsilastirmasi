# Regresyon Modelleri Karşılaştırması

Diabetes veri seti (scikit-learn, 442 örnek, 10 özellik) üzerinde SVM (SVR), KNN, Random Forest, Karar Ağacı ve Naive Bayes modellerinin karşılaştırması. Hedef: bir yıl sonraki hastalık ilerlemesi.

## Yöntem
- 5 katlı çapraz doğrulama (`shuffle=True`, `random_state=42`), tüm modeller için aynı bölmeler
- SVR ve KNN için `StandardScaler`
- SVR, KNN ve Karar Ağacı için GridSearch ile hiperparametre ayarı
- Doğrusal regresyon referans (baz) model olarak eklendi
- **Naive Bayes bir sınıflandırıcıdır.** Hedef 10 quantile aralığına bölünür, tahmin sınıf olasılıkları ile sınıf ortalamalarından üretilir. Bu yüzden diğer modellere göre dezavantajlıdır.

## Sonuçlar

| Model | R² | RMSE | MAE |
|---|---|---|---|
| SVM (SVR) | 0.479 | 55.0 | 44.0 |
| Linear (baz) | 0.478 | 54.8 | 44.3 |
| Random Forest | 0.430 | 57.4 | 46.6 |
| KNN | 0.415 | 58.3 | 46.7 |
| Naive Bayes | 0.354 | 60.8 | 48.5 |
| Karar Ağacı | 0.339 | 61.9 | 49.6 |

![Sonuçlar](results.png)

## Yorum
- **SVM:** Veri küçük ve büyük ölçüde doğrusal olduğu için en iyi sonucu verdi; doğrusal regresyonla hemen hemen aynı.
- **Random Forest:** Çok sayıda ağacın ortalaması varyansı düşürdü (tek ağaç R² 0.339 → 0.430).
- **KNN:** Az örnekte komşular seyrek, gürültülü özellikler uzaklığı bozuyor.
- **Karar Ağacı:** Tek ağaç aşırı uyum sağlıyor (yüksek varyans).
- **Naive Bayes:** Hedefi sınıflara bölmek bilgi kaybettiriyor, özellikler bağımsız değil.

Bu sıralama bu veri setine özgüdür. Daha büyük ve doğrusal olmayan verilerde Random Forest'ın öne geçmesi beklenir; bu depoda test edilmedi.

## Çalıştırma
```bash
pip install -r requirements.txt
python regression_comparison.py
```
Çıktılar: `results.csv`, `results.png`.
