# 😷 Real-Time Face Mask Detection System

A real-time computer vision system that detects human faces from a webcam and classifies whether each detected person is wearing a face mask.

## 🚀 Features

* Real-time webcam detection
* OpenCV DNN face detection
* MobileNetV2-based mask classification
* Mask / No Mask classification
* Confidence score
* Visual warning for people without masks
* Audio alert for detected violations
* Press `Q` to stop the webcam

## 🧠 System Architecture

```text
Webcam
   ↓
OpenCV DNN Face Detector
   ↓
Face Detection
   ↓
Face Cropping
   ↓
Image Preprocessing
   ↓
MobileNetV2 Mask Classifier
   ↓
┌───────────────┬────────────────┐
│     MASK      │    NO MASK     │
│   Green Box   │    Red Box     │
└───────────────┴────────────────┘
                       ↓
                  Audio Alert
```

## 🛠️ Technologies

* Python
* TensorFlow / Keras
* MobileNetV2
* OpenCV
* NumPy
* OpenCV DNN

## 📂 Project Structure

```text
face-mask-detector/
│
├── app/
│   ├── __init__.py
│   └── detector.py
│
├── models/
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
│
├── notebooks/
│   ├── 01_dataset_cleaning.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_model_evaluation.ipynb
│
├── results/
│   ├── confusion_matrix.png
│   ├── training_history.png
│   └── classification_report.txt
│
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/face-mask-detector.git
cd face-mask-detector
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Running the Detector

Make sure your webcam is connected.

Then run:

```bash
python app/mask_detector.py
```

The system will open the webcam and begin detecting faces.

Press:

```text
Q
```

to close the webcam.

## 📊 Machine Learning Pipeline

The project follows this pipeline:

1. Dataset collection
2. Dataset cleaning
3. Image preprocessing
4. Data augmentation
5. Transfer learning
6. MobileNetV2 training
7. Model evaluation
8. OpenCV DNN face detection
9. Real-time mask classification
10. Audio alert integration

## ⚠️ Dataset

The training dataset is not included in this repository.

Place the dataset locally inside:

```text
dataset/
├── with_mask/
└── without_mask/
```

## 🔮 Future Improvements

* Improve face detection under difficult lighting
* Add multi-person tracking
* Improve inference speed
* Convert the model to TensorFlow Lite
* Deploy to an edge device
* Add violation logging
* Add a web dashboard
* Add hardware buzzer integration

## 👨‍💻 Author

Oyediran Abdulmalik Adewale

Mechatronics and Systems Engineering
