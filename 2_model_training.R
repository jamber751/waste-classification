# ==============================================================================
# 1. Настройка среды и установка пакетов
#
library(reticulate)
use_condaenv("/Users/jamber/miniforge3/envs/r-tf-m1", required = TRUE)
setwd("/Users/jamber/uni/waste")
#
# install.packages(c("keras", "tensorflow", "tidyverse", "reticulate"))
# ==============================================================================

# Загрузка необходимых библиотек
library(keras)
library(tidyverse)
library(ggplot2)

# ==============================================================================
# 2. Определение параметров и путей к данным
# ==============================================================================

# Размеры изображений, ожидаемые MobileNetV2
img_width <- 224
img_height <- 224
target_size <- c(img_width, img_height)

# Общие параметры
batch_size <- 32
epochs <- 20 # Эпохи для первого этапа (Transfer Learning)
fine_tune_epochs <- 10 # Дополнительные эпохи для Fine-tuning
num_classes <- 6 # Предполагаем 6 классов (например: Cardboard, Glass, Metal, Paper, Plastic, Trash)

# Укажите путь к корневой папке с данными
# ПРИМЕЧАНИЕ: Убедитесь, что папки 'train' и 'validation' существуют и содержат данные
root_dir <- "./data_waste_classification" 
train_dir <- file.path(root_dir, "train")
validation_dir <- file.path(root_dir, "validation")

# ==============================================================================
# 3. Загрузка данных и аугментация (Data Augmentation)
# ==============================================================================

# Создание генератора изображений для аугментации и масштабирования
# Масштабируем пиксели к диапазону [0, 1]
train_datagen <- image_data_generator(
  rescale = 1/255,
  rotation_range = 40,
  width_shift_range = 0.2,
  height_shift_range = 0.2,
  shear_range = 0.2,
  zoom_range = 0.2,
  horizontal_flip = TRUE,
  fill_mode = "nearest"
)

# Генератор для валидационных данных (только масштабирование)
validation_datagen <- image_data_generator(rescale = 1/255)

# Создание итераторов данных
# ПРЕДУПРЕЖДЕНИЕ: В реальной работе убедитесь, что пути train_dir/validation_dir существуют
train_generator <- flow_images_from_directory(
  train_dir,
  generator = train_datagen,
  target_size = target_size,
  batch_size = batch_size,
  class_mode = "categorical"
)

validation_generator <- flow_images_from_directory(
  validation_dir,
  generator = validation_datagen,
  target_size = target_size,
  batch_size = batch_size,
  class_mode = "categorical"
)

# ==============================================================================
# 4. Определение модели с использованием Трансферного обучения (Transfer Learning)
# ==============================================================================

# Загрузка предобученной модели MobileNetV2 (без верхних слоев)
conv_base <- application_mobilenet_v2(
  weights = "imagenet",
  include_top = FALSE,
  input_shape = c(img_width, img_height, 3)
)

# Замораживание весов базовой модели (MobileNetV2)
freeze_weights(conv_base)

# Построение полной модели с использованием ФУНКЦИОНАЛЬНОГО API
inputs <- layer_input(shape = c(img_width, img_height, 3)) 

# Передаем входной тензор через conv_base и добавляем новые слои
output_tensor <- inputs %>%
  conv_base() %>%
  layer_global_average_pooling_2d() %>% # Усреднение признаков
  layer_dense(units = 512, activation = "relu") %>% # Дополнительный плотный слой
  layer_dropout(rate = 0.5) %>% # Регуляризация
  layer_dense(units = num_classes, activation = "softmax") # Выходной слой

# Создаем финальную модель
model <- keras_model(inputs = inputs, outputs = output_tensor)

# Вывод структуры модели
summary(model)

# ==============================================================================
# 5. Компиляция и обучение модели (Этап 1: Transfer Learning)
# ==============================================================================

# Компиляция модели (ИСПРАВЛЕНО: используем синтаксис $)
model$compile(
  loss = "categorical_crossentropy",
  optimizer = optimizer_adam(learning_rate = 1e-4), # Низкий learning rate для настройки
  metrics = list("accuracy")
)

# Обучение модели
message("Начало этапа 1: Transfer Learning (Обучение только новых слоев)...")
history <- model$fit(
  train_generator,
  steps_per_epoch = as.integer(train_generator$n %/% batch_size),
  epochs = as.integer(epochs),
  validation_data = validation_generator,
  validation_steps = as.integer(validation_generator$n %/% batch_size),
  verbose = 2
)

# ==============================================================================
# 6. Оценка результатов (Этап 1)
# ==============================================================================

# Визуализация результатов обучения (Accuracy)
plot_data_tl <- data.frame(
  epoch = 1:epochs,
  acc = history$history$accuracy,
  val_acc = history$history$val_accuracy
)

plot_history_accuracy <- ggplot(plot_data_tl, aes(x = epoch)) +
  geom_line(aes(y = acc, color = "Training Accuracy"), linewidth = 1) +
  geom_line(aes(y = val_acc, color = "Validation Accuracy"), linewidth = 1) +
  scale_color_manual(values = c("Training Accuracy" = "blue", "Validation Accuracy" = "red")) +
  labs(
    title = "Training and Validation Accuracy (Transfer Learning)",
    y = "Accuracy",
    x = "Epoch"
  ) +
  theme_minimal() +
  theme(legend.title = element_blank())

print(plot_history_accuracy)

# ------------------------------------------------------------------------------
# 7. ДОПОЛНИТЕЛЬНЫЕ ШАГИ: Разморозка слоев и Fine-tuning (Тонкая настройка)
# ------------------------------------------------------------------------------

message("Начало этапа 2: Fine-tuning (Тонкая настройка)...")

# 1. Разморозка слоев MobileNetV2
# Размораживаем последние несколько блоков (например, с 13-го блока)
unfreeze_weights(conv_base, from = "block_13_expand")

# 2. Перекомпиляция модели с очень низким Learning Rate (ИСПРАВЛЕНО: используем $)
model$compile(
  loss = "categorical_crossentropy",
  # Уменьшаем Learning Rate в 10 раз для тонкой настройки
  optimizer = optimizer_adam(learning_rate = 1e-5), 
  metrics = list("accuracy")
)

# 3. Продолжение обучения (Fine-tuning) (ИСПРАВЛЕНО: используем $ и добавлены initial_epoch)
history_fine_tune <- model$fit(
  train_generator,
  steps_per_epoch = as.integer(train_generator$n %/% batch_size),
  # Указываем общее количество эпох и начальную эпоху
  epochs = as.integer(epochs + fine_tune_epochs), 
  initial_epoch = as.integer(epochs),
  validation_data = validation_generator,
  validation_steps = as.integer(validation_generator$n %/% batch_size),
  verbose = 2
)

# 4. Визуализация результатов тонкой настройки (Комбинированная история)
# Объединение истории обучения
history_combined <- list(
  metrics = list(
    acc = c(history$history$accuracy, history_fine_tune$history$accuracy),
    val_acc = c(history$history$val_accuracy, history_fine_tune$history$val_accuracy)
  )
)

plot_history_combined_accuracy <- ggplot(data.frame(
  epoch = 1:(epochs + fine_tune_epochs), 
  train_acc = history_combined$metrics$acc, 
  val_acc = history_combined$metrics$val_acc
), aes(x = epoch)) +
  geom_line(aes(y = train_acc, color = "Training Accuracy"), linewidth = 1) +
  geom_line(aes(y = val_acc, color = "Validation Accuracy"), linewidth = 1) +
  # Добавляем вертикальную линию, показывающую начало Fine-tuning
  geom_vline(xintercept = epochs, linetype = "dashed", color = "gray") +
  scale_color_manual(values = c("Training Accuracy" = "blue", "Validation Accuracy" = "red")) +
  labs(
    title = "Combined Accuracy (Transfer Learning + Fine-tuning)",
    subtitle = paste("Fine-tuning starts after Epoch", epochs),
    y = "Accuracy",
    x = "Total Epoch"
  ) +
  theme_minimal() +
  theme(legend.title = element_blank())

print(plot_history_combined_accuracy)

# 5. Сохранение итоговой модели
save_model_hdf5(model, "waste_classification_model_final.h5")

message("Обучение (Transfer Learning + Fine-tuning) завершено. Модель сохранена в waste_classification_model_final.h5.")
