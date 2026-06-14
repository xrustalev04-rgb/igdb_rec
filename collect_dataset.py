import requests
import json
from igdb.wrapper import IGDBWrapper
import pickle

STEPS = 50
GAMES_PER_STEP = 500


def collect():
    func_var = []
    targ_var = []
    wrapper = IGDBWrapper("ydf8a4ncyjw5arjc2dap7h5sqqdc0s", "zgsx27f4duhkdj1kpjt02332zhbcgc")
    for i in range(0, STEPS):
        byte_array = wrapper.api_request(
            'games',
            f'fields genres, themes, game_modes, similar_games.genres, similar_games.themes, similar_games.game_modes; '
            f'limit {GAMES_PER_STEP}; offset {i * GAMES_PER_STEP};'
        )
        parsed = json.loads(byte_array)
        #print(parsed)
        for it in parsed:
            tmp_func = []
            tmp_func.append(it.get('genres') or [])
            tmp_func.append(it.get('themes') or [])
            tmp_func.append(it.get('game_modes') or [])
            if (tmp_func[0] == [] or tmp_func[1]== [] or tmp_func[2] == []):
                continue
            sim = it.get('similar_games' or [])
            if (sim != None):
                tmp_targ = []
                tmp_targ_genres = []
                tmp_targ_themes = []
                tmp_targ_modes = []
                for iter in sim:
                    tmp_targ_genres += iter.get('genres') or []
                    tmp_targ_themes += iter.get('themes') or []
                    tmp_targ_modes += iter.get('game_modes') or []
                tmp_targ.append(list(set(tmp_targ_genres)))
                tmp_targ.append(list(set(tmp_targ_themes)))
                tmp_targ.append(list(set(tmp_targ_modes)))
                if (tmp_targ[0] == [] or tmp_targ[1] == [] or tmp_targ[2] == []):
                    continue
                targ_var.append(tmp_targ)
                func_var.append(tmp_func)
            else:
                continue

    return func_var, targ_var


func_var, targ_var = collect()

#print(func_var, "\n\n\n\n", targ_var)

with open('func_var.pkl', 'wb') as f:
    pickle.dump(func_var, f)

with open('targ_var.pkl', 'wb') as f:
    pickle.dump(targ_var, f)