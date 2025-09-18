import cv2
import numpy as np
import glob
import pandas as pd
import pickle

def resize_to_fit(image, width, height):
    (h, w) = image.shape[:2]
    if w > h:
        image = cv2.resize(image, (width, int(h * width / w)))
    else:
        image = cv2.resize(image, (int(w * height / h), height))
    padW = (width - image.shape[1]) // 2
    padH = (height - image.shape[0]) // 2
    image = cv2.copyMakeBorder(image, padH, padH, padW, padW, cv2.BORDER_REPLICATE)
    return cv2.resize(image, (width, height))

captcha_images_list = []
captcha_labels = []

captcha_files = glob.glob("generated_captcha_images/*.png")

for file_path in captcha_files:
    filename = file_path.split("\\")[-1]  
    captcha_text = filename.split(".")[0]

    image = cv2.imread(file_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.copyMakeBorder(gray, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    contours = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]

    letter_regions = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w / h > 1.25:
            half_w = w // 2
            letter_regions.append((x, y, half_w, h))
            letter_regions.append((x + half_w, y, half_w, h))
        else:
            letter_regions.append((x, y, w, h))

    if len(letter_regions) != len(captcha_text):
        continue

    letter_regions = sorted(letter_regions, key=lambda x: x[0])

    letters_array = []
    for bbox in letter_regions:
        x, y, w, h = bbox
        letter_image = gray[y-2:y+h+2, x-2:x+w+2]
        letter_image = resize_to_fit(letter_image, 20, 20)
        letter_image = np.expand_dims(letter_image, axis=2)
        letters_array.append(letter_image)

    captcha_images_list.append(letters_array)
    captcha_labels.append(captcha_text)

df = pd.DataFrame({
    "captcha_letters": captcha_images_list,
    "captcha_text": captcha_labels
})


with open("captcha_dataset.pkl", "wb") as f:
    pickle.dump(df, f)

