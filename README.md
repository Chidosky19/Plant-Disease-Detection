# Plant Disease Detection Using Convolutional Neural Networks (CNN)

## 1. Project Overview

This project uses Deep Learning and Convolutional Neural Networks (CNN) to identify plant diseases from images of plant leaves.

The system allows users to upload a leaf image through a web application and predicts whether the plant is healthy or affected by a particular disease.

## 2. Project Objectives

- To develop a CNN model for plant disease classification.
- To identify different plant diseases from leaf images.
- To classify uploaded images into 15 plant disease categories.
- To build a simple web application for making predictions.
- To demonstrate the application of Artificial Intelligence in agriculture.

## 3. Dataset Description

The project uses the PlantVillage dataset.

Dataset information:
- Total images: 20,638
- Number of classes: 15
- Training images: 16,511
- Validation images: 4,127
- Image size: 128 × 128 pixels.

The dataset contains images of healthy and diseased pepper, potato, and tomato leaves.

## 4. Methodology

The following steps were used:

1. Dataset collection.
2. Image loading and preprocessing.
3. Image resizing to 128 × 128 pixels.
4. Splitting the dataset into training and validation sets.
5. Building a CNN model.
6. Training the model using the Adam optimizer.
7. Evaluating the model using validation accuracy.
8. Saving the trained model.
9. Developing a Streamlit web application for predictions.

## 5. Model Architecture

The CNN model consists of:

- Input layer.
- Rescaling layer.
- Three convolutional layers.
- Three max-pooling layers.
- Flatten layer.
- Dense layer with 128 neurons.
- Dropout layer.
- Softmax output layer.

The model uses sparse categorical cross-entropy as its loss function.

## 6. Model Performance

The model was trained for 10 epochs.

Final results:

- Training accuracy: 90.34%
- Validation accuracy: 88.35%
- Training images: 16,511
- Validation images: 4,127

The model achieved a promising validation accuracy of 88.35%.

## 7. Application Development

A web application was developed using Streamlit.

Users can:
1. Open the application.
2. Upload a plant leaf image.
3. Click the Detect Plant Disease button.
4. View the predicted disease and confidence score.

A test image was successfully classified as Tomato Healthy with 99.80% confidence.

## 8. Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Streamlit
- Pillow
- Convolutional Neural Networks

## 9. Project Structure

```text
Plant_Disease_Detection/
│
├── datasets/
│   └── PlantVillage/
│
├── models/
│   ├── plant_disease_model.keras
│   └── class_names.json
│
├── reports/
│   └── training_accuracy.png
│
├── src/
│
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## 10. How to Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Launch the application:

```bash
streamlit run app.py
```

## 11. Conclusion

This project successfully demonstrates how Convolutional Neural Networks can be used to identify plant diseases from leaf images.

The trained model achieved 88.35% validation accuracy and was successfully integrated into a Streamlit application.

The system demonstrates how machine learning can support agricultural disease identification and contribute to improved crop management.

## 12. Limitations and Future Improvements

- The model is trained on a limited set of plant categories.
- Images taken under different lighting conditions may affect predictions.
- More plant species and disease categories can be added.
- Future work can explore transfer learning to improve model performance.
- The system should be tested with more real-world field images.

**Note:** This application provides experimental machine learning predictions and should not replace professional agricultural diagnosis.