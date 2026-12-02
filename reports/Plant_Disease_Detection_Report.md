# PLANT DISEASE DETECTION USING CONVOLUTIONAL NEURAL NETWORKS (CNN)

## 1. INTRODUCTION

Agriculture plays an important role in food production and economic development. However, plant diseases can reduce crop quality and yield, resulting in financial losses for farmers.

Traditional plant disease identification often requires visual inspection by agricultural experts. This project develops a machine learning system that uses Convolutional Neural Networks (CNN) to identify plant diseases from images of leaves.

The system allows users to upload an image of a plant leaf and receive a predicted disease category through a simple web application.

## 2. AIM AND OBJECTIVES

### Aim

To develop a deep learning system that identifies plant diseases from leaf images using Convolutional Neural Networks.

### Objectives

1. To collect and prepare a plant leaf image dataset.
2. To preprocess images for machine learning.
3. To develop a CNN model for plant disease classification.
4. To train and evaluate the model.
5. To develop a web application for image upload and disease prediction.

## 3. DATASET DESCRIPTION

The PlantVillage dataset was used for this project.

The dataset contains 20,638 images divided into 15 categories.

The categories cover healthy and diseased leaves from pepper, potato, and tomato plants.

Dataset distribution:

- Total images: 20,638
- Training images: 16,511
- Validation images: 4,127
- Number of classes: 15
- Image dimensions: 128 × 128 pixels.

The dataset was divided into 80% training data and 20% validation data.

## 4. METHODOLOGY

The following steps were followed during development:

### 4.1 Data Collection

Plant leaf images were obtained from the PlantVillage dataset.

### 4.2 Image Preprocessing

The images were resized to 128 × 128 pixels to ensure that they had a consistent input size.

Pixel values were normalized using a rescaling layer to bring them into a range between 0 and 1.

### 4.3 Model Development

A Convolutional Neural Network was developed using TensorFlow and Keras.

The model contains:

- Input layer.
- Rescaling layer.
- Three convolutional layers.
- Three max-pooling layers.
- Flatten layer.
- Dense layer with 128 neurons.
- Dropout layer.
- Softmax output layer.

### 4.4 Model Training

The model was trained using:

- Optimizer: Adam.
- Loss function: Sparse Categorical Cross-Entropy.
- Epochs: 10.
- Batch size: 32.
- Image size: 128 × 128.

### 4.5 Model Evaluation

The model was evaluated using validation accuracy and validation loss.

## 5. RESULTS AND DISCUSSION

After training for 10 epochs, the model achieved the following results:

| Performance Metric | Result |
|---|---:|
| Training Accuracy | 90.34% |
| Validation Accuracy | 88.35% |
| Training Images | 16,511 |
| Validation Images | 4,127 |
| Number of Classes | 15 |

The results show that the CNN model learned useful patterns from the training images and was able to classify images in the validation dataset.

A test prediction was also performed through the web application. An uploaded tomato leaf image was classified as Tomato Healthy with a confidence score of 99.80%.

The training accuracy graph was saved in the reports folder.

## 6. SYSTEM IMPLEMENTATION

The system was implemented using Python.

TensorFlow and Keras were used to build and train the CNN model.

Streamlit was used to develop the web application.

The application allows users to:

1. Upload a plant leaf image.
2. View the uploaded image.
3. Click the disease detection button.
4. View the predicted plant disease.
5. View the prediction confidence.

## 7. TOOLS AND TECHNOLOGIES

The following tools and technologies were used:

- Python: Programming language.
- TensorFlow: Deep learning framework.
- Keras: CNN model development.
- NumPy: Numerical operations.
- Matplotlib: Data visualization.
- Streamlit: Web application development.
- Pillow: Image processing.
- Visual Studio Code: Development environment.

## 8. LIMITATIONS

The project has some limitations:

1. The dataset contains only 15 plant disease categories.
2. The model may perform differently on images captured under real farm conditions.
3. Poor lighting and image quality may affect predictions.
4. The model has not been tested extensively on independent real-world images.

## 9. FUTURE IMPROVEMENTS

Future improvements may include:

1. Adding more plant species and disease categories.
2. Using transfer learning models such as MobileNetV2.
3. Testing the model with more real-world plant images.
4. Improving the prediction accuracy.
5. Developing a mobile application for farmers.

## 10. CONCLUSION

This project successfully developed a plant disease detection system using Convolutional Neural Networks.

The model was trained using the PlantVillage dataset containing 20,638 images across 15 categories.

It achieved a training accuracy of 90.34% and a validation accuracy of 88.35%.

The trained model was integrated into a Streamlit web application that allows users to upload plant leaf images and receive disease predictions.

The project demonstrates the usefulness of deep learning in agricultural image classification and provides a foundation for further research into automated plant disease identification.

## 11. REFERENCES

1. PlantVillage Dataset.
2. TensorFlow and Keras Documentation.
3. Python Documentation.
4. Streamlit Documentation.
5. Research literature on Convolutional Neural Networks and plant disease classification.