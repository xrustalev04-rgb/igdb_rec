import telebot
import telebot.types as types
from igdb.wrapper import IGDBWrapper
import json
from datetime import datetime
import re
import requests
import pickle
from sklearn.model_selection import train_test_split
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
from matplotlib import pyplot as plt
from keras.models import load_model


bot = telebot.TeleBot('8469825938:AAEr05ObVKIP41vHinfaUkv6f1z_5uc6Hns')
TWITCH_CLIENT_ID="nw7ap0135bep7yjm1zetuafbzzueu9"
TWITCH_CLIENT_SECRET="k7tgsum8ih4u4b2lt2ngq2x2ml47jh"
RAWG_API_KEY="4ba2e9a8806f4c519ed0f06f99293cd5"
MODEL = load_model("trained_model.keras")

TAGS = {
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

TAGS_UNMARKED = ["Point-and-click", "Fighting", "Shooter", "Music", "Platform", "Puzzle", "Racing", "RTS", "RPG",
                 "Simulator", "Sport", "Strategy", "TBS", "Tactcal", "Hack and slash", "Quizz", "Pinball", "Adventure",
                 "Indie", "Arcade", "Visual Novel", "Card & Board Game", "MOBA"]

THEMES_UNMARKED = ['Drama', 'Non-fiction', 'Sandbox', 'Educational', 'Kids', 'Open world', 'Warfare', 'Party',
                   '4X (explore, expand, exploit, and exterminate)', 'Mystery', 'Action', 'Fantasy', 'Science fiction',
                   'Horror', 'Thriller', 'Survival', 'Historical', 'Stealth', 'Comedy', 'Business', 'Romance']

GAME_MODES_UNMARKED = ['Single player', 'Multiplayer', 'Co-operative', 'Split screen',
                       'Massively Multiplayer Online (MMO)', 'Battle Royale']


def tg_format(str):
    return str.replace(".", "\\.").replace("-", "\\-").replace("!", "\\!").replace("+", "\\+").replace("#", "\\#").replace("_", "\\_").replace("*", "\\*").replace("[", "\\[").replace("]", "\\]").replace("{", "\\{").replace("}", "\\}").replace("~", "\\~").replace("`", "\\`").replace(">", "\\>").replace("<", "\\<").replace("=", "\\=").replace("(", "\\(").replace(")", "\\)").replace("|", "\\|").replace("—", "\\—")


def format_choosing(str):
    str = ''.join(ch for ch in str if ch.isdigit() or ch == ' ')
    result = [int(num) for num in str.split()]
    return result


def translateMatrix(y1, y2, y3):
    y1 = y1[0]
    y1_max = np.argpartition(y1, -2)[-2:]
    y1_max = y1_max[np.argsort(y1[y1_max])[::-1]]
    y1_max_str = [TAGS_UNMARKED[y1_max[0]], TAGS_UNMARKED[y1_max[1]]]

    y2 = y2[0]
    y2_max = np.argpartition(y2, -2)[-2:]
    y2_max = y2_max[np.argsort(y2[y2_max])[::-1]]
    y2_max_str = [THEMES_UNMARKED[y2_max[0]], THEMES_UNMARKED[y2_max[1]]]

    y3 = y3[0]
    y3_max = np.argpartition(y3, -2)[-2:]
    y3_max = y3_max[np.argsort(y3[y3_max])[::-1]]
    y3_max_str = [GAME_MODES_UNMARKED[y3_max[0]], GAME_MODES_UNMARKED[y3_max[1]]]
    return y1_max_str, y2_max_str, y3_max_str


def pick_keys(y1, y2, y3):
    y1_max_int = []
    for y in y1:
        for it in TAGS.keys():
            if (TAGS[it] == y):
                y1_max_int.append(it)
                continue
    y2_max_int = []
    for y in y2:
        for it in THEMES.keys():
            if (THEMES[it] == y):
                y2_max_int.append(it)
                continue
    y3_max_int = []
    for y in y3:
        for it in GAME_MODES.keys():
            if (GAME_MODES[it] == y):
                y3_max_int.append(it)
                continue
    return y1_max_int, y2_max_int, y3_max_int


@bot.message_handler(commands=["start"])
def greetMsg(message):
    btnMarkup = types.ReplyKeyboardMarkup()
    btn1 = types.KeyboardButton("Поиск игры по названию")
    btn2 = types.KeyboardButton("Персональная подборка игр по тегам")
    btn3 = types.KeyboardButton("Справка по тегам")
    btnMarkup.row(btn1, btn2, btn3)
    bot.send_message(message.chat.id, "Поиск игры по названию- Нужно ввести название игры. Затем выбрать желаемую "
                                      "игру из предложенного списка. После этого Вы получите подробную информацию об "
                                      "игре\n\nПерсональная подборка игр по тегам- Вам нужно будет выбрать теги, "
                                      "тематику и игровой режим, а бот подберёт наиболее подходящую под описание игру."
                                      "\n\nСправка по тегам- Вы увидите список, объясняющий значение используемых "
                                      "тегов, тем и игровых режимов."
                                      , reply_markup=btnMarkup)
    bot.register_next_step_handler(message, markupHandler)


def markupHandler(message):
    btnMarkup = types.ReplyKeyboardMarkup()
    btn1 = types.KeyboardButton("Поиск игры по названию")
    btn2 = types.KeyboardButton("Персональная подборка игр по тегам")
    btn3 = types.KeyboardButton("Справка по тегам")
    btnMarkup.row(btn1, btn2, btn3)
    if message.text == "Поиск игры по названию":
        bot.reply_to(message, "Введите название игры", parse_mode='MarkdownV2', reply_markup=None)
        bot.register_next_step_handler(message, pickNameHandler)
    elif message.text == "Персональная подборка игр по тегам":
        str = "Пожалуйста, выберите желаемые теги:\n"
        for t in TAGS_UNMARKED:
            key = next((k for k, v in TAGS.items() if v == t), None)
            str += f"{key}\. {tg_format(t)}\n"
        msg = bot.send_message(message.chat.id, str, parse_mode='MarkdownV2', reply_markup=None)
        bot.register_next_step_handler(msg, select_themes)
    elif message.text == "Справка по тегам":
        str = "Теги:\n" \
              "Point-and-click: Клики мышью\n" \
              "Fighting: Файтинг/драка\n" \
              "Shooter: Стрелялка\nMusic: Ритм/музыка\n" \
              "Platform: Платформер\nPuzzle: Головоломка\n" \
              "Racing: Гонки\nRTS: Стратегия в реальном времени\n" \
              "RPG: Ролевая игра\nSimulator: Симулятор\nSport: Спорт\n" \
              "Strategy: Стратегия\nTBS: Пошаговая стратегия\nTactical: Тактическая игра\n" \
              "Hack and slash: Рубка врагов\n" \
              "Quizz: Викторина\n" \
              "Pinball: Пинбол\n" \
              "Adventure: Приключение\n" \
              "Indie: Инди\n" \
              "Arcade: Аркада\n" \
              "Visual Novel: Визуальный роман\n" \
              "Card & Board Game: Карты/настолка\n" \
              "MOBA: Онлайн-арена\n\n" \
              "Тематики:\n" \
              "Drama: Драма\n" \
              "Non-fiction: Нон-фикшн\n" \
              "Sandbox: Песочница\n" \
              "Educational: Обучающая\n" \
              "Kids: Для детей\n" \
              "Open world: Открытый мир\n" \
              "Warfare: Военные действия\n" \
              "Party: Вечеринка/партийная\n" \
              "4X: Глобальная стратегия\n" \
              "Mystery: Тайна/детектив\n" \
              "Action: Экшен\n" \
              "Fantasy: Фэнтези\n" \
              "Science fiction: Научная фантастика\n" \
              "Horror: Хоррор/ужасы\n" \
              "Thriller: Триллер\n" \
              "Survival: Выживание\n" \
              "Historical: Историческая\n" \
              "Stealth: Стелс\n" \
              "Comedy: Комедия\n" \
              "Business: Бизнес\n" \
              "Romance: Романтика" \
              "Игровые режимы:\n\n" \
              "Single player: Одиночная\n" \
              "Multiplayer: Многопользовательская\n" \
              "Co-operative: Кооператив\n" \
              "Split screen: Разделённый экран\n" \
              "Massively Multiplayer Online (MMO): MMO\n" \
              "Battle Royale: Королевская битва"
        msg = bot.send_message(message.chat.id, tg_format(str),
                               parse_mode='MarkdownV2', reply_markup=btnMarkup)
        bot.register_next_step_handler(msg, markupHandler)
    else:

        msg = bot.send_message(message.chat.id, "Не понял команду, возвращаюсь в основное меню",
                               parse_mode='MarkdownV2', reply_markup=btnMarkup)
        bot.register_next_step_handler(msg, markupHandler)


def select_themes(message):
    collect = []
    if (format_choosing(message.text)):
        collect.append(format_choosing(message.text))
    else:
        msg = bot.send_message(message.chat.id, "Необходимо выбрать хоть что-то. Возвращаюсь в основное меню."
                                   , parse_mode='MarkdownV2', reply_markup=None)
        bot.register_next_step_handler(msg, greetMsg)
    str = "Выберите желаемые темы:\n"
    for t in THEMES_UNMARKED:
        key = next((k for k, v in THEMES.items() if v == t), None)
        str += f"{key}\. {tg_format(t)}\n"
    msg = bot.send_message(message.chat.id, str, parse_mode='MarkdownV2', reply_markup=None)
    print("tags collect:", collect)
    bot.register_next_step_handler(msg, select_game_modes, collect=collect)


def select_game_modes(message, collect):
    if (format_choosing(message.text)):
        collect.append(format_choosing(message.text))
    else:
        msg = bot.send_message(message.chat.id, "Необходимо выбрать хоть что-то. Возвращаюсь в основное меню."
                                   , parse_mode='MarkdownV2', reply_markup=None)
        bot.register_next_step_handler(msg, greetMsg)
    str = "Выберите желаемые игровые режимы:\n"
    for t in GAME_MODES_UNMARKED:
        key = next((k for k, v in GAME_MODES.items() if v == t), None)
        str += f"{key}\. {tg_format(t)}\n"
    msg = bot.send_message(message.chat.id, str, parse_mode='MarkdownV2', reply_markup=None)
    print("themes collect:", collect)
    bot.register_next_step_handler(msg, calculate_prediction, collect=collect)


def calculate_prediction(message, collect):
    if (format_choosing(message.text)):
        collect.append(format_choosing(message.text))
    else:
        message = bot.send_message(message.chat.id, "Необходимо выбрать хоть что-то. Возвращаюсь в основное меню."
                                   , parse_mode='MarkdownV2', reply_markup=None)
        bot.register_next_step_handler(message, greetMsg)
    print("game modes collect:", collect)
    x1 = np.array(collect[0], dtype=np.int32).reshape(1, -1)
    x2 = np.array(collect[1], dtype=np.int32).reshape(1, -1)
    x3 = np.array(collect[2], dtype=np.int32).reshape(1, -1)
    y1, y2, y3 = MODEL.predict([x1, x2, x3])
    y1_max_str, y2_max_str, y3_max_str = translateMatrix(y1, y2, y3)
    y1_max_int, y2_max_int, y3_max_int = pick_keys(y1_max_str, y2_max_str, y3_max_str)
    btnMarkup = types.ReplyKeyboardMarkup()
    btn1 = types.KeyboardButton("Популярная")
    btn2 = types.KeyboardButton("Не популярная")
    btnMarkup.row(btn1, btn2)
    msg = bot.send_message(message.chat.id, "Выберите, вы хотите популярную игру, или нишевую",
                           parse_mode='MarkdownV2', reply_markup=btnMarkup)
    bot.register_next_step_handler(msg, choose_style, y1=y1_max_int, y2=y2_max_int, y3=y3_max_int)


def choose_style(message, y1, y2, y3):
    btnMarkup = types.ReplyKeyboardMarkup()
    btn1 = types.KeyboardButton("Поиск игры по названию")
    btn2 = types.KeyboardButton("Персональная подборка игр по тегам")
    btn3 = types.KeyboardButton("Справка по тегам")
    btnMarkup.row(btn1, btn2, btn3)
    wrapper = IGDBWrapper("ydf8a4ncyjw5arjc2dap7h5sqqdc0s", "zgsx27f4duhkdj1kpjt02332zhbcgc")
    str = ''
    if message.text == "Популярная":
        temp_request = f'fields name, rating; where game_modes = {y3} & genres = {y1} & themes = {y2}; sort rating desc;'
        temp_request = temp_request.replace("[", "(").replace("]", ")")
        print(temp_request)
        byte_array = wrapper.api_request(
            'games',
            temp_request
        )
        parsed = json.loads(byte_array)

        if (len(parsed) == 0):
            str += "Не удалось найти игру по полным параметрам, поиск по сокращённым\n"
            temp_request = f'fields name, rating; where game_modes = {y3[0]} & genres = {y1[0]} & themes = {y2[0]};' \
                           f' sort rating desc;'
            temp_request = temp_request.replace("[", "(").replace("]", ")")
            byte_array = wrapper.api_request(
                'games',
                temp_request
            )
            parsed = json.loads(byte_array)
            if (len(parsed) == 0):
                bot.send_message(message.chat.id,
                                 tg_format("Не удалось найти ни одной игры, возвращение в основное меню"),
                                 reply_markup=btnMarkup)
                bot.register_next_step_handler(message, markupHandler)
                return
        count = 0
        for it in parsed:
            count += 1
            str += f'{count}\. {tg_format(it["name"])}\n'
        bot.send_message(message.chat.id, str, parse_mode='MarkdownV2', reply_markup=btnMarkup)
        msg = bot.send_message(message.chat.id, "Возвращение в начало. Выберите действие", reply_markup=btnMarkup)
        bot.register_next_step_handler(msg, markupHandler)
    elif message.text == "Не популярная":
        temp_request = f'fields name, rating; where game_modes = {y3} & genres = {y1} & themes = {y2}; sort rating asc;'
        temp_request = temp_request.replace("[", "(").replace("]", ")")
        print(temp_request)
        byte_array = wrapper.api_request(
            'games',
            temp_request
        )
        parsed = json.loads(byte_array)

        if (len(parsed) == 0):
            str += "Не удалось найти игру по полным параметрам, поиск по сокращённым\n"
            temp_request = f'fields name, rating; where game_modes = {y3[0]} & genres = {y1[0]} & themes = {y2[0]};' \
                           f' sort rating asc;'
            temp_request = temp_request.replace("[", "(").replace("]", ")")
            byte_array = wrapper.api_request(
                'games',
                temp_request
            )
            parsed = json.loads(byte_array)
            if (len(parsed) == 0):
                bot.send_message(message.chat.id,
                                 tg_format("Не удалось найти ни одной игры, возвращение в основное меню"),
                                 reply_markup=btnMarkup)
                bot.register_next_step_handler(message, markupHandler)
                return
        count = 0
        for it in parsed:
            count += 1
            str += f'{count}\. {tg_format(it["name"])}\n'
        bot.send_message(message.chat.id, str, parse_mode='MarkdownV2', reply_markup=None)
        msg = bot.send_message(message.chat.id, "Возвращение в начало. Выберите действие", reply_markup=btnMarkup)
        bot.register_next_step_handler(msg, markupHandler)


def pickNameHandler(message):
    btnMarkup = types.ReplyKeyboardMarkup()
    btn1 = types.KeyboardButton("Поиск игры по названию")
    btn2 = types.KeyboardButton("Персональная подборка игр по тегам")
    btn3 = types.KeyboardButton("Справка по тегам")
    btnMarkup.row(btn1, btn2, btn3)

    wrapper = IGDBWrapper("ydf8a4ncyjw5arjc2dap7h5sqqdc0s", "zgsx27f4duhkdj1kpjt02332zhbcgc")

    game_name = message.text
    byte_array = wrapper.api_request(
        'games',
        f'search "{game_name}"; fields name, first_release_date, id, url; limit 30;'
    )
    parsed = json.loads(byte_array)

    if (len(parsed) == 0):
        bot.send_message(message.chat.id, tg_format("Не удалось найти ни одной игры, возвращение в основное меню"),
                         reply_markup=btnMarkup)
        bot.register_next_step_handler(message, markupHandler)
        return

    final_string = tg_format("Что Вы имели в виду?\n")
    count = 0
    final_date = "unknown"
    games_arr = []
    for it in parsed:
        final_string += f"{str(count + 1)} [{tg_format(it['name'])}]({tg_format(it['url'])}) "
        try:
            tmp_date = it['first_release_date']
            final_date = str(datetime.utcfromtimestamp(tmp_date).date())
        except:
            pass
        count += 1
        final_string += tg_format(f"{final_date}\n\n")
        games_arr.append(it['id'])

    final_string += tg_format("Укажите номер игры в списке для получения дополнительной информации")

    msg = bot.send_message(message.chat.id, final_string, disable_web_page_preview=True, parse_mode='MarkdownV2')
    bot.register_next_step_handler(msg, searchNameHandler, games_arr=games_arr)


def searchNameHandler(message, games_arr):
    btnMarkup = types.ReplyKeyboardMarkup()
    btn1 = types.KeyboardButton("Поиск игры по названию")
    btn2 = types.KeyboardButton("Персональная подборка игр по тегам")
    btn3 = types.KeyboardButton("Справка по тегам")
    btnMarkup.row(btn1, btn2, btn3)

    number = re.search(r'\d+', message.text)
    if (number == None):
        bot.send_message(message.chat.id, "Не удалось получить число, возвращение в основное меню",
                         reply_markup=btnMarkup)
        bot.register_next_step_handler(message, markupHandler)
        return

    wrapper = IGDBWrapper("ydf8a4ncyjw5arjc2dap7h5sqqdc0s", "zgsx27f4duhkdj1kpjt02332zhbcgc")
    game_id = games_arr[int(number.group()) - 1]
    byte_array = wrapper.api_request(
        'games',
        f'fields name, url, summary, storyline, similar_games, external_games.url; where id = {game_id};'
    )
    parsed = json.loads(byte_array)
    game_name = parsed[0]['name']

    if (len(parsed) == 0):
        bot.send_message(message.chat.id, "Не удалось найти подробности, возвращение в основное меню",
                         reply_markup=btnMarkup)
        bot.register_next_step_handler(message, markupHandler)
        return

    final_string = "[" + parsed[0]['name'] + "](" + parsed[0]['url'] + ")\n"
    try:
        if len(parsed[0]['summary']) > 220: final_string += tg_format(parsed[0]['summary'][:220] + "...\n\n")
        else: final_string += tg_format(parsed[0]['summary'] + "\n\n")
    except:
        print("Нет краткого описания")
    try:
        if len(parsed[0]['storyline']) > 220: final_string += tg_format(parsed[0]['storyline'][:220] + "...\n\n")
        else: final_string += tg_format(parsed[0]['storyline'] + "\n\n")
    except:
        print("Нет фабулы")
    try:
        game_similar = parsed[0]['similar_games']
        similar_list = []
        for idx in game_similar:
            byte_array = wrapper.api_request(
                'games',
                f'fields name, url; offset 0; where id = {idx};'
            )
            temp = json.loads(byte_array)
            similar_list.append(temp)
            if (len(similar_list) == 3):
                break
        final_string += "Похожие игры:\n"
        for i in range(len(similar_list)):
            final_string += "[" + tg_format(similar_list[i][0]['name']) + "](" + similar_list[i][0]['url'] + ")\n"
    except:
        print("Нет похожих игр")

    appid = None
    for game in parsed:
        try:
            for external in game['external_games']:
                if 'url' in external and 'steampowered.com' in external['url']:
                    appid = external['url'].replace("https://store.steampowered.com/app/", "")
                    break
        except:
            print("Нет кодов external_games")

    price_str = "—"
    online_str = "—"
    if appid != None:
        # Сначала RU
        p = requests.get(f"https://store.steampowered.com/api/appdetails?appids={appid}&cc=RU", timeout=8)
        if p.ok:
            data = p.json().get(str(appid), {})
            if data.get("success") and data.get("data"):
                po = data["data"].get("price_overview", {})
                price_str = po.get("final_formatted", "—")
            else:
                # Если запретили, то US
                p_us = requests.get(f"https://store.steampowered.com/api/appdetails?appids={appid}&cc=US", timeout=5)
                if p_us.ok:
                    data_us = p_us.json().get(str(appid), {})
                    po_us = data_us.get("data", {}).get("price_overview", {})
                    price_str = po_us.get("final_formatted", "—")

        o = requests.get(f"https://api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers/v0001/?appid={appid}",
                         timeout=8)
        if o.ok:
            online_str = o.json().get("response", {}).get("player_count", "—")

    rating = "—"
    ratings_count = 0
    ratings_dist = ""

    rawg_data = None
    if RAWG_API_KEY:
        try:
            rs = requests.get(f"https://api.rawg.io/api/games?key={RAWG_API_KEY}&search={game_name}&page_size=3",
                              timeout=8)
            if rs.ok:
                for res in rs.json().get("results", []):
                    if game_name.lower() in res.get("name", "").lower():
                        slug = res.get("slug")
                        if slug:
                            rd = requests.get(f"https://api.rawg.io/api/games/{slug}?key={RAWG_API_KEY}", timeout=8)
                            if rd.ok:
                                d = rd.json()
                                if isinstance(d, dict) and (d.get("released") or d.get("tags")):
                                    rawg_data = d
                                    has_rawg = True
                                    break
        except:
            pass
    genres = "unknown"
    tag_slugs = "unknown"
    if rawg_data and isinstance(rawg_data, dict):
        rating = f"{rawg_data.get('rating', 0):.1f}"
        ratings_count = rawg_data.get("ratings_count", 0)
        ratings = rawg_data.get("ratings") or []
        if ratings:
            ratings_dist = ", ".join(f"{r.get('title', '?')}: {r.get('percent', 0)}%" for r in ratings)
        tags = rawg_data.get("tags") or []

        slug = rawg_data.get("slug")
        if slug:
            try:
                genres = ",".join(g.get("slug", "") for g in rawg_data.get("genres", [])[:4] if g.get("slug"))
                tag_slugs = ",".join(t.get("slug", "") for t in tags[:12] if t.get("slug"))
                filters = []
                if genres: filters.append(f"genres={genres}")
                if tag_slugs: filters.append(f"tags={tag_slugs}")
            except:
                pass

    price_btn = types.InlineKeyboardButton(text=f"Цена: {price_str}", url=f"https://store.steampowered.com/app/{appid}")
    online_btn = types.InlineKeyboardButton(text=f"Онлайн: {online_str}")
    rating_btn = types.InlineKeyboardButton(text=f"Рейтинг: {rating} | {ratings_count}")
    price_rating_btns = types.InlineKeyboardMarkup()
    price_rating_btns.row(price_btn, online_btn, rating_btn)

    if ratings_dist:
        final_string += f"\nРейтинг: {tg_format(ratings_dist)}\n\n"

    final_string += f"Жанр: {tg_format(genres)}\n\n"
    final_string += f"Теги: {tg_format(tag_slugs)}\n\n"

    bot.send_message(message.chat.id, final_string, parse_mode='MarkdownV2', reply_markup=price_rating_btns,
                     disable_web_page_preview=True)
    msg = bot.send_message(message.chat.id, "Возвращение в начало. Выберите действие", reply_markup=btnMarkup)
    bot.register_next_step_handler(msg, markupHandler)


bot.infinity_polling()