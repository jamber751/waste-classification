# ==============================================================================
# DATA_SPLITTER.R - Скрипт для разделения данных на тренировочную и валидационную выборки
#
# Этот скрипт принимает необработанные данные (разделенные по классам в
# исходной папке) и копирует их в новую структуру с папками 'train' и 'validation'.
#
# ==============================================================================

library(fs)
library(tidyverse)

setwd("/Users/jamber/uni/waste")

# --- 1. Определение параметров ---
# Исходная папка с данными. Предполагается, что внутри нее лежат подпапки-классы (e.g., 'Cardboard', 'Glass', etc.)
source_root_dir <- "data" 

# Корневая папка, куда будут сохранены train/validation папки (должна совпадать с root_dir в waste_classification.R)
target_root_dir <- "./data_waste_classification"

# Процент данных, который пойдет в тренировочный набор (80% / 20%)
train_split_ratio <- 0.8

# --- 2. Подготовка целевых директорий ---

# Создаем базовые папки для Train и Validation
dir_create(file.path(target_root_dir, "train"), recurse = TRUE)
dir_create(file.path(target_root_dir, "validation"), recurse = TRUE)

# Получаем список всех папок-классов в исходной директории
class_dirs <- dir_ls(source_root_dir, type = "directory")
class_names <- basename(class_dirs)

if (length(class_names) == 0) {
  stop(paste("Не найдено папок-классов в:", source_root_dir, 
             ". Убедитесь, что внутри папки лежат подпапки с классами изображений."))
}

message(paste("Найденные классы:", paste(class_names, collapse = ", ")))

# --- 3. Разделение и копирование файлов ---

for (class_name in class_names) {
  # Полный путь к исходной папке класса
  source_class_dir <- file.path(source_root_dir, class_name)
  
  # Полные пути к целевым папкам train и validation
  target_train_dir <- file.path(target_root_dir, "train", class_name)
  target_validation_dir <- file.path(target_root_dir, "validation", class_name)
  
  # Создаем целевые папки для каждого класса
  dir_create(target_train_dir)
  dir_create(target_validation_dir)
  
  # Получаем список всех файлов изображений в исходной папке
  all_files <- dir_ls(source_class_dir, type = "file")
  num_files <- length(all_files)
  
  if (num_files == 0) {
    warning(paste("В папке", source_class_dir, "нет файлов. Пропускаем."))
    next
  }
  
  # Определяем, сколько файлов пойдет в train
  num_train <- round(num_files * train_split_ratio)
  
  # Случайным образом выбираем индексы для train
  train_indices <- sample(seq_len(num_files), size = num_train)
  
  # Разделение файлов
  train_files <- all_files[train_indices]
  validation_files <- all_files[-train_indices]
  
  message(sprintf("Класс '%s': Всего %d файлов. Train: %d, Validation: %d", 
                  class_name, num_files, length(train_files), length(validation_files)))
  
  # Копирование в train
  file_copy(
    path = train_files,
    new_path = file.path(target_train_dir, basename(train_files)),
    overwrite = TRUE
  )
  
  # Копирование в validation
  file_copy(
    path = validation_files,
    new_path = file.path(target_validation_dir, basename(validation_files)),
    overwrite = TRUE
  )
}

message("Разделение данных завершено. Данные готовы к обучению в папке:")
message(target_root_dir)