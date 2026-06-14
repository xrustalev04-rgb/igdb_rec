import pickle
import sklearn
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
import keras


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


def process_subset(embedding_layer, input_tensor):
    embedded = embedding_layer(input_tensor)
    aggregated = keras.layers.GlobalAveragePooling1D()(embedded)
    return aggregated


def compileModel():
    input_1 = keras.layers.Input(shape=(None,), name='genres')
    input_2 = keras.layers.Input(shape=(None,), name='themes')
    input_3 = keras.layers.Input(shape=(None,), name='game_modes')

    embedding_layer = keras.layers.Embedding(LEN_TOTAL_TAGS, 32)

    processed_1 = process_subset(embedding_layer, input_1)
    processed_2 = process_subset(embedding_layer, input_2)
    processed_3 = process_subset(embedding_layer, input_3)

    # Объединяем все три вектора
    concatenated = keras.layers.Concatenate()([processed_1, processed_2, processed_3])

    dense_1 = keras.layers.Dense(64, activation='relu')(concatenated)
    dropout = keras.layers.Dropout(0.3)(dense_1)
    dense_2 = keras.layers.Dense(32, activation='relu')(dropout)
    output_1 = keras.layers.Dense(LEN_GENRES, activation='sigmoid', name='genres_output')(dense_2)
    output_2 = keras.layers.Dense(LEN_THEMES, activation='sigmoid', name='themes_output')(dense_2)
    output_3 = keras.layers.Dense(LEN_GAME_MODES, activation='sigmoid', name='game_modes_output')(dense_2)
    fOptimizer = keras.optimizers.Adam(learning_rate=0.01, clipnorm=1.0)
    fMetricList = [keras.losses.MeanSquaredError(),
                   keras.losses.MeanAbsoluteError()]  # Дополнительные метрики для оценки ошибок/потерь

    model = keras.Model(inputs=[input_1, input_2, input_3], outputs=[output_1, output_2, output_3])
    model.compile(
        optimizer=fOptimizer,
        loss={
            'genres_output': 'binary_crossentropy',
            'themes_output': 'binary_crossentropy',
            'game_modes_output': 'binary_crossentropy'
        },
        metrics={
            'genres_output': fMetricList,
            'themes_output': fMetricList,
            'game_modes_output': fMetricList
        }
    )

    return model


model = compileModel()
model.summary()

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)