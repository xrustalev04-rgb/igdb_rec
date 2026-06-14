import pickle
from sklearn.model_selection import train_test_split
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
from matplotlib import pyplot as plt
from keras.models import save_model


GENRES = {
    2: "Point-and-click", 4: "Fighting", 5: "Shooter", 7: "Music", 8: "Platform", 9: "Puzzle", 10: "Racing", 11: "RTS",
    12: "RPG", 13: "Simulator", 14: "Sport", 15: "Strategy", 16: "TBS", 24: "Tactcal", 25: "Hack and slash",
    26: "Quizz", 30: "Pinball", 31: "Adventure", 32: "Indie", 33: "Arcade", 34: "Visual Novel", 35: "Card & Board Game",
    36: "MOBA"
}

THEMES = {
    31: 'Drama', 32: 'Non-fiction', 33: 'Sandbox', 34: 'Educational', 35: 'Kids', 38: 'Open world', 39: 'Warfare',
    40: 'Party', 41: '4X (explore, expand, exploit, and exterminate)', 43: 'Mystery', 1: 'Action',
    17: 'Fantasy', 18: 'Science fiction', 19: 'Horror', 20: 'Thriller', 21: 'Survival', 22: 'Historical', 23: 'Stealth',
    27: 'Comedy', 28: 'Business', 44: 'Romance'
}

GAME_MODES = {
    1: 'Single player', 2: 'Multiplayer', 3: 'Co-operative', 4: 'Split screen',
    5: 'Massively Multiplayer Online (MMO)', 6: 'Battle Royale'
}

LEN_GENRES = len(GENRES)
LEN_THEMES = len(THEMES)
LEN_GAME_MODES = len(GAME_MODES)

LEN_TOTAL_TAGS = LEN_GENRES + LEN_THEMES + LEN_GAME_MODES

totalHistoryDict = dict()
totalHistoryLossTrain = list()  # Вспомогательный список для хранения полной истории обучения
totalHistoryLossTest = list()  # Вспомогательный список для хранения полной истории обучения
globalEpochCounter = 0


def showCustomPlot():
    print(totalHistoryLossTrain[-5:])  # Осмотрим последние значения выбранной оценки потерь (LossVal = mean_squared_error)

    plt.plot(totalHistoryLossTrain, label='train', color='#1f77b4')
    if 'val_loss' in history.history.keys():
        plt.plot(totalHistoryLossTest, label='test', color='#ff7f0e')
    plt.title("История изменений выбраной оценки потерь (LossVal = binary_crossentropy)")
    plt.ylabel("Оценка потерь (binary_crossentropy)")
    plt.xlabel("Эпохи обучения")
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.show()


def loadDataset():
    with open('func_var.pkl', 'rb') as f:
        func_var = pickle.load(f)

    with open('targ_var.pkl', 'rb') as f:
        targ_var = pickle.load(f)

    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    return func_var, targ_var, model


func_var, targ_var, model = loadDataset()

X_train, X_test, y_train, y_test = train_test_split(func_var, targ_var, test_size=0.2, random_state=42)

for index in range(0, len(X_train) // 5000):
    print(f"Обучение на образце №{index} x={X_train[index]} y={y_train[index]}")

    x_sample = X_train[index]
    y_sample = y_train[index]

    x1 = np.array(x_sample[0], dtype=np.int32).reshape(1, -1)
    x2 = np.array(x_sample[1], dtype=np.int32).reshape(1, -1)
    x3 = np.array(x_sample[2], dtype=np.int32).reshape(1, -1)

    genres_one_hot = np.zeros((1, 23), dtype=np.float32)
    genre_list = list(GENRES.keys())
    for tag_id in y_sample[0]:
        if tag_id in genre_list:
            idx = genre_list.index(tag_id)
            if 0 <= idx < 23:
                genres_one_hot[0, idx] = 1

    themes_one_hot = np.zeros((1, 21), dtype=np.float32)
    theme_list = list(THEMES.keys())
    for tag_id in y_sample[1]:
        if tag_id in theme_list:
            idx = theme_list.index(tag_id)
            if 0 <= idx < 21:
                themes_one_hot[0, idx] = 1

    game_modes_one_hot = np.zeros((1, 6), dtype=np.float32)
    mode_list = list(GAME_MODES.keys())
    for tag_id in y_sample[2]:
        if tag_id in mode_list:
            idx = mode_list.index(tag_id)
            if 0 <= idx < 6:
                game_modes_one_hot[0, idx] = 1


    history = model.fit(
        x=[x1, x2, x3],
        y=[genres_one_hot, themes_one_hot, game_modes_one_hot],
        epochs=20,
        batch_size=128,
        verbose=1
    )
    globalEpochCounter += 1

    totalHistoryLossTrain.extend(history.history['loss'])
    for key in history.history.keys():
        if key not in totalHistoryDict.keys(): totalHistoryDict[key] = list()
        totalHistoryDict[key].extend(history.history[key])


model.save("trained_model.keras")
showCustomPlot()

