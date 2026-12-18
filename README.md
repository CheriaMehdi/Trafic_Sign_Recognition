# Traffic sign recognition | 43-class CNN

A PyTorch classifier trained on the German Traffic Sign Recognition Benchmark (GTSRB). Given a **cropped sign**, the network predicts one of 43 classes. The video demo classifies the entire input frame and assumes the sign has already been isolated.

[Model](neural_network/cnn.py) · [Training loop](training/training.py) · [Class labels](utils/constants.py) · [Video demo](test_video.py)

## Run the included example

Use a Python virtual environment with a desktop display. Install PyTorch 2.0 or newer with a compatible torchvision build for the weights-only loader.

```bash
git clone https://github.com/CheriaMehdi/Trafic_Sign_Recognition.git
cd Trafic_Sign_Recognition
python -m pip install -r requirements.txt "torch>=2.0"
python test_video.py
```

The script loads `best_model.pth`, reads `dataset/cropped.mp4` and overlays the predicted class. Press Escape to stop. Use only a trusted checkpoint. For a different clip, change the input path in the script.

## Train and evaluate

Download [GTSRB](https://www.kaggle.com/datasets/meowmeowmeow/gtsrb-german-traffic-sign) and extract it under `dataset/gtsrb_dataset/`:

```text
dataset/gtsrb_dataset/
├── Train/      # one directory for each class, 0 to 42
├── Test/       # image paths referenced by Test.csv
├── Meta.csv
└── Test.csv
```

Run `python main.py` from the repository root with Tk available for Matplotlib. Back up the supplied checkpoint first if you want to keep it. Training writes the best checkpoint to the same filename.

- The loader reserves a stratified 10% validation split. Training applies random rotation and colour jitter.
- Five convolutional layers extract features from 32 × 32 RGB inputs. Pooling, dropout and a fully connected head produce 43 class scores.
- The script reports test accuracy, per-class metrics and a confusion matrix. Evaluate the held-out test set separately from the video demonstration.

## Interpreting predictions

The model always selects a class, even if the frame contains no recognizable sign. Partial occlusion, motion blur and background clutter can change the prediction. A full road-scene application would also need a localization step.

## License

This project uses the GTSRB dataset from Kaggle. Please refer to the dataset's license terms.

## References

- [GTSRB Dataset](https://www.kaggle.com/datasets/meowmeowmeowmeow/gtsrb-german-traffic-sign)
- [Original GTSRB Paper](http://benchmark.ini.rub.de/)

- [Video](https://youtube.com/shorts/60PevMQFm4g?si=LhV9TPgDfObSE5_x)
