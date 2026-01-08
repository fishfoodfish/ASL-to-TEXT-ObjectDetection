ASL TO TEXT COMMUNICATION SYSTEM

OVERVIEW
This project is a real-time American Sign Language (ASL) to English text system designed to help deaf and hard-of-hearing users communicate with voice-based systems such as Amazon Alexa.

Using a webcam, the system recognizes ASL fingerspelling, stabilizes noisy predictions, builds words and sentences, and optionally applies AI-powered autocorrection to produce natural English output. The interface displays the live camera feed alongside a text panel showing the detected text.

WHAT THIS PROJECT DOES

• Detects ASL letters in real time using a trained computer vision model
• Converts letters into words and sentences
• Reduces jitter, random letters, and duplicate characters
• Displays text in a clean side-by-side interface
• Optionally autocorrects and translates text into natural English using an LLM
• Serves as a bridge between sign language and voice-first systems

KEY FEATURES

    REAL-TIME ASL RECOGNITION
    The system uses a YOLO-based object detection model trained on ASL letter images to recognize fingerspelling from a live webcam feed.

    TEMPORAL SMOOTHING AND STABILITY
    To prevent flickering and accidental inputs, predictions are smoothed over multiple frames. A letter is only accepted when it remains stable for a sufficient duration. After a letter is committed, the system requires the hand to change or disappear before accepting another letter.

    WORD AND SENTENCE CONSTRUCTION
    Recognized letters automatically build into a word. Pressing SPACE commits the word into a sentence and clears the word box. Backspace and clear functionality are also supported.

    SIDE-BY-SIDE INTERFACE
    The interface shows the camera feed on one side and a text panel on the other. The text panel displays the current word being spelled and the full sentence below it.

    AI-POWERED AUTOCORRECTION (OPTIONAL)
    Pressing ENTER sends the sentence to a language model using a predefined prompt. The model autocorrects spelling errors caused by noisy letter-by-letter input and returns clean English text, which replaces the sentence display.

HOW IT WORKS

    Camera Input
    The webcam captures live video frames, which are mirrored for natural interaction.

    Letter Detection
    A trained YOLO model detects ASL letters in each frame. Only the most confident detection is used.

    Prediction Smoothing
    Recent predictions are stored in a rolling buffer. A majority vote determines whether a letter is stable enough to commit.

    Commit Logic
    A letter is committed only once per stable hold. The system waits for the hand to change or disappear before accepting the next letter.

    Text Assembly
    Letters form words. Words form sentences. Keyboard input controls when words are committed or corrected.

    Autocorrection (On Demand)
    When requested, the sentence is sent to a language model for correction and translation to natural English.

CONTROLS

    SPACE
    Commit the current word into the sentence

    ENTER
    Autocorrect and translate the sentence into English

    BACKSPACE
    Delete the last letter or sentence character

    C
    Clear the word and sentence

    ESC
    Exit the program

DATASET AND TRAINING (REQUIRED)

    This repository does not include a training dataset.

    Users are expected to provide and train their own ASL dataset. Any dataset formatted for YOLO object detection can be used.

    DATASET STRUCTURE

    Your dataset must follow the standard YOLO format:

    your_dataset/
    train/
    images/
    labels/
    valid/
    images/
    labels/
    test/ (optional)
    images/
    labels/
    data.yaml

    The data.yaml file defines training paths and class names for ASL letters.

    Example data.yaml contents:

    train: train/images
    val: valid/images

    names:
    0: A
    1: B
    2: C
    3: D
    ...

TRAINING YOUR OWN MODEL

    Prepare your dataset in YOLO format and ensure data.yaml is correctly configured.

    Train the model using Ultralytics YOLO:

    from ultralytics import YOLO

    model = YOLO("yolov10n.pt")

    model.train(
    data="path/to/your_dataset/data.yaml",
    epochs=50,
    imgsz=640,
    device="cpu"
    )

    After training, YOLO will generate a trained model file:

    runs/detect/train*/weights/best.pt

USING YOUR TRAINED MODEL

    After training is complete, update the application to load your trained model.

    In main.py, set:

    MODEL_PATH = "path/to/runs/detect/train*/weights/best.pt"

    The application will now use your trained dataset and class labels.

    WHY THE DATASET IS NOT INCLUDED

    • Keeps the repository small and clean
    • Allows users to train on custom data
    • Supports different lighting conditions and hand styles
    • Makes the system adaptable to other sign languages or symbol sets

    LIMITATIONS AND FUTURE WORK

    • Currently supports ASL fingerspelling, not full ASL grammar
    • Accuracy depends heavily on dataset quality and lighting
    • Future improvements may include gesture-based word commit, full sign recognition, and direct integration with voice assistants

SUMMARY

This project provides a complete ASL-to-text pipeline while intentionally leaving dataset creation and training to the user.

You bring the data.
You train the model.
You load the data.yaml and best.pt file.