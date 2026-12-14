# 🚗 Smart Car Accident Detection

Deep-learning classification of road scenes into **accident, dense_traffic, fire, sparse_traffic**, with a Streamlit web app
for images and videos. Graduation project, Yarmouk University (Data Science & AI).

## Pipeline
1. **EDA**: class balance, corrupt files, duplicates / train-test leakage, image sizes, sample images, colour and brightness
2. **Preprocessing**: resize to 224x224, train/validation split from `train/`, class weights, augmentation (flip, rotation, zoom, contrast)
3. **Models**: custom CNN vs ResNet50V2 (transfer learning: frozen head, then fine-tuning)
4. **Evaluation** on a held-out test set: accuracy, precision / recall / F1, confusion matrices, error analysis
5. **Streamlit app**: image upload, and video analysis with smoothed alerts (several detections in a row)

## Results
Best model: **resnet50v2** (selected on validation accuracy).

| Model | Val accuracy | Test accuracy | Macro F1 |
|---|---|---|---|
| custom_cnn | 84.58% | 84.50% | 84.65% |
| resnet50v2 (best) | 94.58% | 92.25% | 92.26% |

Per-class results for **resnet50v2** (test set):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| accident | 90.3% | 93.5% | 91.9% |
| dense_traffic | 96.1% | 86.5% | 91.1% |
| fire | 97.0% | 96.5% | 96.7% |
| sparse_traffic | 86.4% | 92.5% | 89.4% |

![Confusion matrices](reports/confusion_matrices.png)
![Model comparison](reports/model_comparison.png)

### EDA
![Class distribution](reports/eda_class_distribution.png)
![Samples](reports/eda_samples.png)

### Training
![Custom CNN](reports/training_curves_custom_cnn.png)
![ResNet50V2](reports/training_curves_resnet50v2.png)

### Error analysis
![Errors](reports/error_analysis.png)

## Run it
Open `Smart_Accident_Detection_Full.ipynb` in Google Colab (GPU runtime) and run all cells, or locally:
```bash
pip install -r requirements.txt
streamlit run app.py        # needs models/best_model.keras
```
**Pre-trained model:** download `best_model.keras` from the [Releases page](https://github.com/omar-alshorman/smart-car-accident-detection/releases/tag/v1.0) and place it in a `models/` folder next to `app.py`.

## Data quality notes
- Corrupt images found and excluded from the EDA: 0
- Exact duplicate files: 126
- Images present in both train and test: 18

## Limitations
- The app classifies single frames (video = frame sampling + smoothing), not a temporal model
- The app shows alerts but does not send notifications to emergency services
- The dataset has limited lighting, weather and camera-angle variety, so real CCTV footage will perform worse
- Single train/validation split and a single random seed

## Authors
Omar Alshorman · [LinkedIn](https://www.linkedin.com/in/omar-alshorman-388936221/)
alshormanomar7@gmail.com
