"""
Проверка модели классификации отходов через веб-камеру
"""
from keras.models import load_model
import cv2
import numpy as np

# Загрузка модели
model = load_model("waste_classification_model_final.h5")

# Классы отходов (в алфавитном порядке, как их создал flow_images_from_directory)
class_labels = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Параметры изображения (такие же, как при обучении)
img_width = 224
img_height = 224

# Инициализация камеры (0 - встроенная, 1 - внешняя)
cap = cv2.VideoCapture(0)

print("Нажмите 'q' для выхода, 'SPACE' для заморозки и анализа кадра")

frozen = False
frozen_frame = None
frozen_prediction = None

while True:
    if not frozen:
        ret, frame = cap.read()
        if not ret:
            print("Не удалось получить кадр с камеры")
            break
    else:
        frame = frozen_frame.copy()
    
    # Создаем копию для отображения
    display_frame = frame.copy()
    
    # Если кадр заморожен или нажат пробел, делаем предсказание
    if frozen:
        # Отрисовка результата
        y_offset = 30
        for i, (label, prob) in enumerate(frozen_prediction):
            color = (0, 255, 0) if i == 0 else (255, 255, 255)
            text = f"{label}: {prob*100:.1f}%"
            cv2.putText(display_frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y_offset += 30
        
        # Инструкции
        cv2.putText(display_frame, "SPACE - unfreeze", (10, display_frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    else:
        # Инструкции в режиме реального времени
        cv2.putText(display_frame, "SPACE - freeze and analyze", (10, display_frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Отображение кадра
    cv2.imshow("Waste Classification", display_frame)
    
    # Обработка нажатий клавиш
    key = cv2.waitKey(10) & 0xFF
    
    if key == ord('q'):
        break
    elif key == ord(' '):  # Пробел
        if not frozen:
            # Заморозка и анализ
            frozen = True
            frozen_frame = frame.copy()
            
            # Подготовка изображения для модели
            img = cv2.resize(frame, (img_width, img_height))
            img = img.astype("float32") / 255.0
            img = np.expand_dims(img, axis=0)
            
            # Предсказание
            preds = model.predict(img, verbose=0)[0]
            
            # Сортировка результатов по вероятности
            sorted_indices = np.argsort(preds)[::-1]
            frozen_prediction = [(class_labels[i], preds[i]) for i in sorted_indices]
            
            print("\n--- Результат анализа ---")
            for label, prob in frozen_prediction:
                print(f"{label:10s}: {prob*100:5.1f}%")
        else:
            # Разморозка
            frozen = False
            frozen_frame = None
            frozen_prediction = None

cap.release()
cv2.destroyAllWindows()

