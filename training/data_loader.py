import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

TRAIN_DIR = "dataset/raw/real_vs_fake/real-vs-fake/train"
VALID_DIR = "dataset/raw/real_vs_fake/real-vs-fake/valid"
TEST_DIR = "dataset/raw/real_vs_fake/real-vs-fake/test"


def load_datasets():

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    valid_dataset = tf.keras.utils.image_dataset_from_directory(
        VALID_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    AUTOTUNE = tf.data.AUTOTUNE

    train_dataset = train_dataset.prefetch(AUTOTUNE)
    valid_dataset = valid_dataset.prefetch(AUTOTUNE)
    test_dataset = test_dataset.prefetch(AUTOTUNE)

    return train_dataset, valid_dataset, test_dataset


if __name__ == "__main__":

    train_dataset, valid_dataset, test_dataset = load_datasets()

    print("\nDataset Loaded Successfully!\n")

    print(train_dataset.class_names)